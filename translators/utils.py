import time
import requests


def post_json_with_retry(
    url: str,
    payload: dict,
    headers: dict,
    timeout: int = 30,
    retries: int = 3,
    backoff: float = 0.6,
):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
            else:
                return resp
        except requests.RequestException as e:
            last_err = e
        if attempt < retries:
            time.sleep(backoff * (2 ** (attempt - 1)))
    raise RuntimeError(f"API 請求失敗（重試 {retries} 次）: {last_err}")
