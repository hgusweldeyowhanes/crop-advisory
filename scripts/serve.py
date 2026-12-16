"""Serve the phone app and the agronomist inbox."""

import uvicorn

from cropadv.api import build_app

if __name__ == "__main__":
    uvicorn.run(build_app(), host="127.0.0.1", port=8090)
