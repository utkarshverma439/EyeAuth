# Copyright 2026 Utkarsh Verma
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run the Auvora EyeAuth web service locally: python -m eyeauth.auth.web [--port 8765] [--level high]

For production use uvicorn with several workers behind an HTTPS proxy (see eyeauth/auth/web/app.py and deploy/).
"""
import argparse
import os


def main():
    ap = argparse.ArgumentParser(description="Auvora EyeAuth web service")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--level", choices=["standard", "high", "maximum"], default=None)
    args = ap.parse_args()
    if args.level:
        os.environ["EYEAUTH_LEVEL"] = args.level
    import uvicorn

    print(f"Auvora EyeAuth ready: http://{args.host}:{args.port}  (security level: "
          f"{os.environ.get('EYEAUTH_LEVEL', 'high')})", flush=True)
    uvicorn.run("eyeauth.auth.web.app:create_app", factory=True, host=args.host, port=args.port,
                workers=args.workers, log_level="warning", access_log=False, server_header=False)


if __name__ == "__main__":
    main()
