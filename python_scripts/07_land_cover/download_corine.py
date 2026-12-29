"""
Download CORINE Land Cover rasters (100 m) for the Iberian Peninsula through the
Copernicus Land Monitoring Service (CLMS) download API.

Products:  CLC 2012, CLC 2018 and the CLC change layer 2012-2018 (raster, GeoTIFF)
Region:    the 0.25 deg analysis grid plus a ~0.1 deg margin (same box as CCI LC)
Projection: kept in the original EPSG:3035 (LAEA Europe). Reprojecting a class map
            mixes categories if the resampling method is not nearest neighbour, so it
            is done later, in our own code, in a controlled way.

How the API works (https://eea.github.io/clms-api-docs/):
1. A service key (JSON with a private RSA key) is created once in the CLMS user
   profile ("API Tokens"). It is kept OUTSIDE the repository, in SERVICE_KEY_FILE.
2. The key signs a short JWT; the JWT is exchanged for an access token (1 hour).
3. A data request is posted (product, format, projection, bounding box). The server
   processes it in a queue and returns a TaskID.
4. The task status is polled until it finishes; the result is a ZIP with the
   GeoTIFF inside (the link expires after 72 hours). It is extracted to the
   product folder.

Note on the bounding box: the API documentation is ambiguous about the order of
the 4 coordinates. Its example looks like [West, North, East, South] in EPSG:4326,
which is what is used here. Check the extent of the first file received.

Requirements:
    pip install requests PyJWT cryptography
    + the CLMS service key saved in SERVICE_KEY_FILE

USAGE (from the project root, with the environment activated):
    python python_scripts\\07_land_cover\\download_corine.py
"""

import datetime
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import jwt
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # python_scripts/, for config.py
import config  # noqa: E402

# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------

SERVICE_KEY_FILE = Path.home() / '.clms_service_key.json'

# [West, North, East, South] in EPSG:4326: 0.25 deg grid edges + ~0.1 deg (as CCI LC)
BOUNDING_BOX = [-9.6, 44.1, 4.6, 35.65]
OUTPUT_FORMAT = 'Geotiff'
OUTPUT_PROJECTION = 'EPSG:3035'

# folder name -> (dataset UID, ID of its raster download option), from the CLMS catalogue
PRODUCTS = {
    'clc2012': ('a5ee71470be04d66bcff498f94ceb5dc', 'b1027c88-6256-435b-98a3-62f019cbb381'),
    'clc2018': ('0407d497d3c44bcd93ce8fd5bf78596a', '7bcdf9d1-6ba0-4d4e-afa8-01451c7316cb'),
    'cha2012_2018': ('008e882e9759409fa93157ae4687bef8', 'fbe1f3a7-a622-498f-9bc7-fb4ce2b9d48a'),
}
# CLC 2018 was downloaded first alone, to check the bounding box (it was correct)
PRODUCTS_TO_DOWNLOAD = ['clc2018', 'clc2012', 'cha2012_2018']

API_URL = 'https://land.copernicus.eu/api'
FME_RESULTS_URL = 'https://copernicus-fme.eea.europa.eu/fmedatadownload/results'
OUTPUT_DIR = config.RAW_CORINE_DIR

POLL_EVERY_SECONDS = 60
MAX_WAIT_HOURS = 6

# ---------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------

def log(msg):
    """Print with a timestamp and flush."""
    ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f'[{ts}] {msg}', flush=True)


def get_access_token():
    """Sign a JWT with the service key and exchange it for a 1-hour access token."""
    with open(SERVICE_KEY_FILE) as f:
        service_key = json.load(f)

    now = int(time.time())
    claims = {
        'iss': service_key['client_id'],
        'sub': service_key['user_id'],
        'aud': service_key['token_uri'],
        'iat': now,
        'exp': now + 60 * 60,
    }
    grant = jwt.encode(claims, service_key['private_key'], algorithm='RS256')

    response = requests.post(
        service_key['token_uri'],
        headers={'Accept': 'application/json',
                 'Content-Type': 'application/x-www-form-urlencoded'},
        data={'grant_type': 'urn:ietf:params:oauth:grant-type:jwt-bearer',
              'assertion': grant},
    )
    response.raise_for_status()
    return response.json()['access_token']


def api_get(path, token):
    """
    GET from the API. If the token has expired (HTTP 401), get a new one and retry once.
    Returns (response, token), because the token may have been renewed.
    """
    response = requests.get(API_URL + path, headers={'Accept': 'application/json',
                                                     'Authorization': f'Bearer {token}'})
    if response.status_code == 401:
        token = get_access_token()
        response = requests.get(API_URL + path, headers={'Accept': 'application/json',
                                                         'Authorization': f'Bearer {token}'})
    response.raise_for_status()
    return response, token


def post_request(dataset_uid, download_information_id, token):
    """Post one data request. Returns its TaskID."""
    body = {
        'Datasets': [{
            'DatasetID': dataset_uid,
            'DatasetDownloadInformationID': download_information_id,
            'OutputFormat': OUTPUT_FORMAT,
            'OutputGCS': OUTPUT_PROJECTION,
            'BoundingBox': BOUNDING_BOX,
        }]
    }
    response = requests.post(API_URL + '/@datarequest_post',
                             headers={'Accept': 'application/json',
                                      'Content-Type': 'application/json',
                                      'Authorization': f'Bearer {token}'},
                             json=body)
    if response.status_code >= 400:
        raise RuntimeError(f'request rejected ({response.status_code}): {response.text}')

    answer = response.json()
    if answer.get('ErrorTaskIds'):
        raise RuntimeError(f'request rejected: {answer["ErrorTaskIds"]}')
    return answer['TaskIds'][0]['TaskID']


def result_zip_is_ready(fme_task_id):
    """
    True if the result ZIP of this task already exists on the download server.

    Workaround, NOT documented by the API: the status endpoint can keep saying
    'Queued' after the result is ready (seen on 28-oct-2026: the e-mail arrived, the
    status did not change). The result is served at FME_RESULTS_URL/<FMETaskId>.zip,
    with the FMETaskId that the status endpoint returns.
    """
    url = f'{FME_RESULTS_URL}/{fme_task_id}.zip'
    response = requests.head(url, headers={'User-Agent': 'Mozilla/5.0'})
    return response.status_code == 200


def wait_for_task(task_id, token):
    """Poll the task until it finishes. Returns its download URL."""
    start = time.time()
    while True:
        response, token = api_get(f'/@datarequest_status_get?TaskID={task_id}', token)
        status = response.json()
        state = status.get('Status')
        fme_task_id = status.get('FMETaskId')
        log(f'  task {task_id}: {state}')

        if state == 'Finished_ok':
            return status['DownloadURL']
        if fme_task_id is not None and result_zip_is_ready(fme_task_id):
            log(f'  task {task_id}: result ZIP found on the server (status not yet updated)')
            return f'{FME_RESULTS_URL}/{fme_task_id}.zip'
        if state not in ('In_progress', 'Queued'):
            raise RuntimeError(f'task {task_id} ended with status {state}: {status}')
        if time.time() - start > MAX_WAIT_HOURS * 3600:
            raise RuntimeError(f'task {task_id} not finished after {MAX_WAIT_HOURS} h; '
                               f'check it on the CLMS "Downloading process" page')
        time.sleep(POLL_EVERY_SECONDS)


def move_files_to_top(product_dir):
    """
    The ZIP comes with nested folders (Results/<name>/<name>/...). Move every file
    to product_dir itself and delete the empty folders.
    """
    for path in sorted(product_dir.rglob('*')):
        if path.is_file() and path.parent != product_dir:
            path.replace(product_dir / path.name)

    # delete the now empty folders; in reverse alphabetical order a subfolder
    # ('Results/a/b') always comes before its parent ('Results/a')
    for path in sorted(product_dir.rglob('*'), reverse=True):
        if path.is_dir():
            path.rmdir()


def download_and_extract(url, product_dir):
    """Download the result ZIP to a .part file, extract it and flatten its folders."""
    zip_file = product_dir / 'download.zip'
    temp_file = product_dir / 'download.zip.part'

    # The download server answers 403 to the default 'python-requests' User-Agent
    with requests.get(url, stream=True, headers={'User-Agent': 'Mozilla/5.0'}) as response:
        response.raise_for_status()
        with open(temp_file, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
    os.replace(temp_file, zip_file)
    log(f'  downloaded {zip_file.stat().st_size / 1024**2:.1f} MB')

    with zipfile.ZipFile(zip_file) as archive:
        archive.extractall(product_dir)
    zip_file.unlink()
    move_files_to_top(product_dir)


def find_tif_files(product_dir):
    tif_files = []
    for path in sorted(product_dir.rglob('*')):
        if path.suffix.lower() in ('.tif', '.tiff'):
            tif_files.append(path)
    return tif_files

# ---------------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------------

def main():
    token = get_access_token()
    log('Access token obtained')

    for name in PRODUCTS_TO_DOWNLOAD:
        product_dir = OUTPUT_DIR / name
        product_dir.mkdir(parents=True, exist_ok=True)

        # Resumable: skip products that already have a GeoTIFF
        if find_tif_files(product_dir):
            log(f'{name}: already downloaded, skipped')
            continue

        dataset_uid, download_information_id = PRODUCTS[name]
        log(f'{name}: posting request')
        task_id = post_request(dataset_uid, download_information_id, token)
        log(f'{name}: TaskID {task_id}, waiting (polling every {POLL_EVERY_SECONDS} s)')
        url = wait_for_task(task_id, token)
        download_and_extract(url, product_dir)

    # Checks: list what each product folder contains
    log('=' * 50)
    log('CHECKS')
    for name in PRODUCTS_TO_DOWNLOAD:
        product_dir = OUTPUT_DIR / name
        tif_files = find_tif_files(product_dir)
        if not tif_files:
            contents = []
            for path in sorted(product_dir.rglob('*')):
                contents.append(path.name)
            log(f'  {name}: NO GeoTIFF found. Contents: {contents}')
        for path in tif_files:
            log(f'  {name}: {path.relative_to(product_dir)} ({path.stat().st_size / 1024**2:.1f} MB)')
    log('=' * 50)


if __name__ == '__main__':
    main()
