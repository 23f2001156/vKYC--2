import argparse
import asyncio
import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from livekit import api

load_dotenv(".env.local")


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _default_room_name() -> str:
    return f"vkyc-room-{int(time.time())}"


def _phone_suffix(phone_number: str) -> str:
    digits = re.sub(r"\D", "", phone_number)
    return digits[-4:] if digits else "anon"


def _build_metadata(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "phone_number": args.phone,
        "mobile": args.mobile or args.phone,
        "customer_name": args.customer_name,
        "gender": args.gender,
        "circle": args.circle,
        "bank": args.bank,
        "card_name": args.card_name,
        "vkyc_url": args.vkyc_url,
    }
    if args.extra_metadata:
        payload.update(json.loads(args.extra_metadata))
    return payload


async def _ensure_room(lk_api: api.LiveKitAPI, room_name: str) -> bool:
    existing = await lk_api.room.list_rooms(api.ListRoomsRequest(names=[room_name]))
    if existing.rooms:
        return False
    await lk_api.room.create_room(
        api.CreateRoomRequest(
            name=room_name,
            empty_timeout=10 * 60,
            max_participants=4,
        )
    )
    return True


async def run(args: argparse.Namespace) -> None:
    _require_env("LIVEKIT_URL")
    _require_env("LIVEKIT_API_KEY")
    _require_env("LIVEKIT_API_SECRET")
    sip_trunk_id = _require_env("SIP_OUTBOUND_TRUNK_ID")
    if not os.getenv("VOBIZ_API_KEY"):
        print("Warning: VOBIZ_API_KEY is not set. LiveKit SIP trunk may still work if already configured.")

    room_name = args.room or _default_room_name()
    metadata = _build_metadata(args)

    lk_api = api.LiveKitAPI()
    try:
        created = await _ensure_room(lk_api, room_name)
        print(f"Room: {room_name} ({'created' if created else 'already exists'})")

        dispatch_kwargs: dict[str, Any] = {
            "room": room_name,
            "metadata": json.dumps(metadata),
        }
        if args.agent_name:
            dispatch_kwargs["agent_name"] = args.agent_name

        dispatch = await lk_api.agent_dispatch.create_dispatch(
            api.CreateAgentDispatchRequest(**dispatch_kwargs)
        )
        print(f"Agent dispatch created: {dispatch.id}")

        sip_request = api.CreateSIPParticipantRequest(
            room_name=room_name,
            sip_trunk_id=sip_trunk_id,
            sip_call_to=args.phone,
            participant_identity=f"customer-{_phone_suffix(args.phone)}-{int(time.time())}",
            participant_name=args.customer_name,
            participant_metadata=json.dumps(metadata),
            wait_until_answered=not args.no_wait,
        )
        sip_participant = await lk_api.sip.create_sip_participant(sip_request)

        print("Call initiated successfully.")
        print(f"SIP participant ID: {sip_participant.participant_identity}")
        print("Keep `agent.py` running in another terminal for voice interaction.")
    finally:
        await lk_api.aclose()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a VKYC outbound SIP call and dispatch an agent into the same LiveKit room."
    )
    parser.add_argument("--phone", required=True, help="Destination number, usually in E.164 format.")
    parser.add_argument("--room", help="LiveKit room name. If omitted, a timestamped room is used.")
    parser.add_argument(
        "--agent-name",
        default=os.getenv("LIVEKIT_AGENT_NAME", "vkyc-riya-agent"),
        help="Optional LiveKit agent_name for dispatch targeting.",
    )
    parser.add_argument("--customer-name", default="Customer")
    parser.add_argument("--mobile", default="")
    parser.add_argument("--gender", default="Male")
    parser.add_argument("--circle", default="Delhi")
    parser.add_argument("--bank", default="HDFC Bank")
    parser.add_argument("--card-name", default="Regalia Gold")
    parser.add_argument("--vkyc-url", default="https://vkyc.example.com")
    parser.add_argument(
        "--extra-metadata",
        default="",
        help="Optional JSON object merged into metadata, e.g. '{\"lead_id\":\"123\"}'.",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Do not wait for callee to answer before returning.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
