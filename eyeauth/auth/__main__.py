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

"""Command line for EyeAuth (local operator tool).

    python -m eyeauth.auth init                                    # create the template-store key (once)
    python -m eyeauth.auth register alice Natural f1.jpg f2.jpg f3.jpg
    python -m eyeauth.auth add-variant alice "Mask / covered" m1.jpg m2.jpg m3.jpg
    python -m eyeauth.auth verify alice p1.jpg p2.jpg p3.jpg
    python -m eyeauth.auth show alice | list | audit [alice] | delete alice [--variant NAME]

The CLI acts as the local operator: add-variant and delete do not need a step-up login. The web UI does.
Options: --level standard|high|maximum (default: EYEAUTH_LEVEL or high).
Exit code for verify: 0 = match, 1 = no match / refused.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import cv2


def _read(paths):
    imgs = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            sys.exit(f"could not read image: {p}")
        imgs.append(img)
    return imgs


def _print(obj):
    obj = {k: v for k, v in obj.items() if k != "step_up_token"} if isinstance(obj, dict) else obj
    print(json.dumps(obj, indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eyeauth.auth", description="EyeAuth: eye-based 1:1 authentication")
    ap.add_argument("--level", choices=["standard", "high", "maximum"], default=os.environ.get("EYEAUTH_LEVEL", "high"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create the template-store key")
    r = sub.add_parser("register", help="create an account with its first face variant")
    r.add_argument("user_id"); r.add_argument("variant"); r.add_argument("images", nargs="+")
    a = sub.add_parser("add-variant", help="add a face variant (max 3) to an account")
    a.add_argument("user_id"); a.add_argument("variant"); a.add_argument("images", nargs="+")
    v = sub.add_parser("verify", help="check 1-8 frames against an account")
    v.add_argument("user_id"); v.add_argument("images", nargs="+")
    s = sub.add_parser("show", help="show an account's variants and lock state"); s.add_argument("user_id")
    d = sub.add_parser("delete", help="delete an account or one variant")
    d.add_argument("user_id"); d.add_argument("--variant")
    sub.add_parser("list", help="list accounts")
    au = sub.add_parser("audit", help="show the audit log"); au.add_argument("user_id", nargs="?")
    au.add_argument("--limit", type=int, default=20)
    args = ap.parse_args(argv)

    if args.cmd == "init":
        from eyeauth.auth.pipeline import DEFAULT_STORE_KEY
        from eyeauth.auth.store import generate_key_file

        path = os.environ.get("EYEAUTH_STORE_KEY_FILE") or str(DEFAULT_STORE_KEY)
        try:
            print(f"store key created: {generate_key_file(path)} (keep it secret and backed up)")
        except FileExistsError:
            print(f"store key already exists: {path} (not overwritten)")
        return 0

    from eyeauth.auth.config import AuthConfig
    from eyeauth.auth.pipeline import EyeAuthPipeline

    needs_model = args.cmd in ("register", "add-variant", "verify")
    stub = object()  # account management does not need the models
    pipe = EyeAuthPipeline(config=AuthConfig(level=args.level),
                           **({} if needs_model else {"model": stub, "locator": stub, "liveness": stub}))
    with pipe:
        if args.cmd == "register":
            _print(pipe.register(args.user_id, args.variant, _read(args.images)))
        elif args.cmd == "add-variant":
            _print(pipe.add_variant(args.user_id, args.variant, _read(args.images), operator=True))
        elif args.cmd == "verify":
            res = pipe.verify(args.user_id, _read(args.images))
            _print(res)
            return 0 if res["ok"] else 1
        elif args.cmd == "show":
            _print(pipe.account(args.user_id))
        elif args.cmd == "delete":
            _print(pipe.delete_variant(args.user_id, args.variant, operator=True) if args.variant
                   else pipe.delete_user(args.user_id, operator=True))
        elif args.cmd == "list":
            _print({"users": pipe.users()})
        else:
            rows = pipe.store.audit_log(args.user_id, args.limit)
            for row in rows:
                row["ts"] = dt.datetime.fromtimestamp(row["ts"]).isoformat(timespec="seconds")
            print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
