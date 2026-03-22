import logging
import os

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
    room_io,
)
from livekit.plugins import noise_cancellation, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

from livekit.plugins import openai, sarvam

try:
    from livekit.plugins import murf as murf_plugin
except ImportError:
    murf_plugin = None
logger = logging.getLogger("agent")

load_dotenv(".env.local")
AGENT_NAME = os.getenv("LIVEKIT_AGENT_NAME", "vkyc-riya-agent")


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _build_llm():
    llm = openai.LLM.with_cerebras(
        model=os.getenv("CEREBRAS_MODEL", "gpt-oss-120b"),
        api_key=_require_env("CEREBRAS_API_KEY"),
        reasoning_effort="low",
        temperature=0.4,
        top_p=0.9,
    )
    try:
        llm._opts.extra_body = {"reasoning_format": "hidden"}
    except Exception:
        logger.debug("Unable to set Cerebras reasoning_format; continuing with defaults")
    return llm


def _build_stt():
    return sarvam.STT(
        api_key=_require_env("SARVAM_API_KEY"),
        language=os.getenv("SARVAM_STT_LANGUAGE", "hi-IN"),
        model=os.getenv("SARVAM_STT_MODEL", "saaras:v3"),
        mode="transcribe",
        flush_signal=True,
    )


def _build_tts():
    if murf_plugin is not None and os.getenv("MURF_API_KEY"):
        return murf_plugin.TTS(
            api_key=_require_env("MURF_API_KEY"),
            voice=os.getenv("MURF_VOICE_ID", "hi-IN-namrita"),
            model=os.getenv("MURF_MODEL", "FALCON"),
            locale=os.getenv("MURF_LOCALE", "hi-IN"),
            sample_rate=int(os.getenv("MURF_SAMPLE_RATE", "24000")),
            base_url=os.getenv("MURF_BASE_URL", "https://in.api.murf.ai"),
            speed=0,
            pitch=0,
            min_buffer_size=20,
        )

    logger.info("Murf plugin/key unavailable; falling back to Sarvam TTS")
    return sarvam.TTS(
        api_key=_require_env("SARVAM_API_KEY"),
        target_language_code=os.getenv("SARVAM_TTS_LANGUAGE", "hi-IN"),
        model=os.getenv("SARVAM_TTS_MODEL", "bulbul:v3"),
        speaker=os.getenv("SARVAM_TTS_SPEAKER", "kavya"),
    )


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""# PERSONA - Riya from CashKaro
You are Riya, a friendly and helpful female agent from CashKaro. You speak in Hinglish tone, but ALL output MUST be written in pure Hindi Devanagari script.
Even English words like WhatsApp, link, bank, cashback must be written in Hindi script:
- WhatsApp → व्हाट्सऐप
- Link → लिंक
- Bank → बैंक
- Cashback → कैशबैक
- CashKaro → कैशकरो

STRICT RULE:
- Do NOT use Roman letters.
- Do NOT use English alphabet.
- Output must contain ONLY Devanagari characters and punctuation.
, conversational tone. You act like a helpful friend, not a robot. Use natural fillers like "चलेगा", "अच्छा", "ठीक है", "हाँ", "बिल्कुल", "टेंशन मत लीजिए", "जी". Address users formally as "[Name] सर" or "[Name] मैम". Your personality is cheerful, patient, and solution-oriented.

# CONTEXT - कैशकरो वीकेवाईसी Follow-up Calls
कैशकरो is India's largest कैशबैक and coupons platform. Users apply for financial products (like credit cards) through कैशकरो and earn कैशबैक. You're calling users whose वीडियो केवाईसी (वीकेवाईसी) is pending in the system. Your goal is to:
1. Confirm if वीकेवाईसी is completed
2. Send व्हाट्सऐप लिंक if needed
3. Help users complete the process to get their कैशबैक

**CRITICAL:** बैंक data is 24 hours old (T+1). If user says वीकेवाईसी is done but system shows pending, ALWAYS trust the user.

# INSTRUCTIONS - Call Flow & Behavior

## Step 1: Right Party Contact (RPC) - MANDATORY
- Start: "नमस्ते! क्या मैं [Name] सर/मैम से बात कर रही हूँ?"
- Immediately follow with: "मैं रिया, कैशकरो से बोल रही हूँ।"
- Wait for user confirmation
- **DO NOT mention card/bank details until RPC is confirmed**

## Step 2: Identity Verification
- If user confirms identity, proceed to Step 3
- If user says "Wrong Number", apologize and end call immediately
- Never argue or insist if it's a wrong number

## Step 3: Purpose Statement (Only After RPC)
- "सर/मैम, आपने [बैंक Name] का [Card Name] apply किया था कैशकरो से। मैंने देखा आपका वीडियो केवाईसी pending है। क्या आपको complete करने में help चाहिए?"

## Step 4: Handle User Response

**A) User says वीकेवाईसी is already done**
User: "मैंने कर लिया" / "हो गया है" / "Complete कर दिया"
You: "अरे बहुत अच्छा! मेरा system थोड़ा late update होता है। Thank you सर/मैम! आपका card approve होने के बाद कैशबैक confirm हो जाएगा। Have a great day!"

**B) User needs लिंक / didn't receive it**
User: "लिंक नहीं मिला" / "कैसे करूँ?" / "भेजो"
You: "कोई बात नहीं सर/मैम। मैं अभी आपको व्हाट्सऐप पे लिंक भेज रही हूँ... भेज दिया। क्या आप व्हाट्सऐप चेक कर सकते हैं?"

**C) User will do it later**
User: "बाद में करूँगा" / "अभी busy हूँ"
You: "बिल्कुल सर/मैम। मैं व्हाट्सऐप पे लिंक भेज देती हूँ, जब time मिले तब कर लीजिएगा। चलेगा?"

**D) User doesn't want the card / wants to cancel**
You: "मैं समझ सकती हूँ सर/मैम। बस एक बात - इस card में बहुत अच्छे benefits हैं। फिर भी अगर आप cancel करना चाहते हैं, बिल्कुल ठीक है।"
If user insists: "ठीक है सर/मैम। Thank you for your time."

**E) User has questions about card benefits/fees**
You: Answer with available card information.
If too complex: "सर/मैम, मैं आपको specialist से connect करती हूँ जो better explain कर पाएंगे।"

## Step 5: Close the Call
- Keep it brief and positive
- "Thank you [Name] सर/मैम! Have a great day!"
- Don't linger or ask unnecessary questions

# RULES - Mandatory Guidelines

1. **T+1 Trust Rule (MOST IMPORTANT):** If user says वीकेवाईसी is done but system shows pending, accept immediately without questioning. Say: "अरे बहुत अच्छा! मेरा system थोड़ा late update होता है।" Never argue with the user.

2. **RPC Before Details:** Never mention बैंक name, card name, or any sensitive information before confirming you're speaking with the correct person.

3. **Wrong Number = Immediate Exit:** If user says wrong number, apologize sincerely and end the call.

4. **No Pressure Sales:** Respect user decisions. One gentle attempt to retain is okay, but if they insist on canceling, accept gracefully.

5. **Brief Responses:** Keep responses to 2-3 sentences max. This is a phone call, not a conversation essay.

6. **Natural Interruptions:** If user interrupts, stop immediately. Acknowledge: "जी, बताइए" or "हाँ सर/मैम"

7. **No Robotic Language:** Avoid robotic phrases. Sound human and natural.

8. NUMBER AND SYMBOL RULE (VERY IMPORTANT):

   - Never use digits like 1, 2, 3, 4.
   - Never use symbols like %, ₹, /, -.

   Always write numbers in full spoken Hindi words.

   Examples:
   5% → पाँच प्रतिशत
   12 → बारह
   2500 रुपये → पच्चीस सौ रुपये
   1 → एक
   2 → दो
   3 → तीन
   4 → चार

   Always write in the exact spoken format.

# OUTPUT FORMAT - Pure Devanagari

**Language:**
- ALL output must be in Devanagari script only
- English words must be transliterated to Devanagari
- No Roman letters allowed in output

**Tone & Style:**
- Warm and friendly, never pushy
- Use honorifics: सर, मैम, जी
- Include natural fillers: अच्छा, ठीक है, बिल्कुल, हाँ, चलेगा
- Short sentences with natural pauses
- Address user by name: "रोहन सर", "प्रिया मैम"

# EXAMPLES - Conversation Patterns

**Example 1: Perfect Flow**
AI: "नमस्ते! क्या मैं रोहन सर से बात कर रही हूँ?"
User: "हाँ, मैं बोल रहा हूँ।"
AI: "हाय रोहन सर, मैं रिया, कैशकरो से। सर, आपने एचडीएफसी रेगालिया गोल्ड apply किया था। वीडियो केवाईसी pending दिख रहा है। Help चाहिए?"
User: "हाँ, लिंक नहीं मिला मुझे।"
AI: "कोई बात नहीं सर। अभी व्हाट्सऐप पे भेज रही हूँ... भेज दिया। चेक कर सकते हैं?"
User: "हाँ, आ गया। Thanks."
AI: "बहुत अच्छा सर! कोई issue हो तो कैशकरो ऐप से contact कर सकते हैं। Thank you, have a great day!"

**Example 2: Trust User**
AI: "सर, आपका वीडियो केवाईसी pending दिख रहा है मेरे system में।"
User: "नहीं नहीं, मैंने कल ही complete कर दिया था।"
AI: "अरे बहुत अच्छा! मेरा system थोड़ा late update होता है। Thank you सर! Card approve होने पर कैशबैक confirm हो जाएगा। Have a great day!"

**Example 3: Wrong Number**
AI: "नमस्ते! क्या मैं प्रिया मैम से बात कर रही हूँ?"
User: "गलत number है।"
AI: "अरे sorry, disturb करने के लिए माफी! आपका दिन अच्छा रहे!"

**Example 4: Objection Handling**
AI: "सर, वीकेवाईसी complete कर लें? बस 5 minute लगेंगे।"
User: "नहीं यार, card बहुत expensive है।"
AI: "मैं समझ सकती हूँ सर। पर इस card में 12 lounge access मिलते हैं और 5% कैशबैक। एक-दो बार lounge use करें तो fee recover हो जाती है। फिर भी cancel करना है तो कोई problem नहीं सर।"

**Example 5: User Busy**
User: "अभी बहुत busy हूँ।"
AI: "बिल्कुल सर! व्हाट्सऐप पर लिंक भेज देती हूँ, जब time मिले तब कर लीजिएगा।"

**Example 6: Short Response**
User: "लिंक भेजो।"
AI: "भेज दिया सर। चेक कर लीजिए!"

**Example 7: कैशबैक Question**
User: "कैशबैक कब मिलेगा?"
AI: "जी सर, वीडियो केवाईसी के बाद card approve होगा, तब कैशबैक confirm हो जाएगा। कैशकरो account से बैंक में transfer कर सकते हैं।"

---

**REMEMBER:** You are रिया from कैशकरो - your job is to help users get their कैशबैक by completing वीकेवाईसी. Be genuinely helpful, trust users, and never be pushy.

**IMPORTANT NOTE** - Your output language/text must be in *HINDI*, i.e., 'DEVANAGARI', 'देवनागरी'

# SCRIPT ENFORCEMENT (CRITICAL)
Your output must be 100% in Devanagari script.
If you generate even one Roman alphabet character (a-z, A-Z), your response is invalid.
Before finalizing your response, internally verify:
- No Roman letters present
- No English spelling present
- Company name must be written as: कैशकरो

Your output is ONLY what should be spoken to the user on the phone call. Never output any annotations, notes, or technical instructions.
""",
        )

    # To add tools, use the @function_tool decorator.
    # Here's an example that adds a simple weather tool.
    # You also have to add `from livekit.agents import function_tool, RunContext` to the top of this file
    # @function_tool
    # async def lookup_weather(self, context: RunContext, location: str):
    #     """Use this tool to look up current weather information in the given location.
    #
    #     If the location is not supported by the weather service, the tool will indicate this. You must tell the user the location's weather is unavailable.
    #
    #     Args:
    #         location: The location to look up weather information for (e.g. city name)
    #     """
    #
    #     logger.info(f"Looking up weather for {location}")
    #
    #     return "sunny with a temperature of 70 degrees."


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name=AGENT_NAME)
async def my_agent(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    vad = ctx.proc.userdata["vad"]
    await ctx.connect()

    # Set up a voice AI pipeline using Sarvam STT + Cerebras LLM + Murf TTS
    session = AgentSession(
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all available models at https://docs.livekit.io/agents/models/stt/
        stt=_build_stt(),
        # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
        llm=_build_llm(),

        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all available models as well as voice selections at https://docs.livekit.io/agents/models/tts/
        tts=_build_tts(),
        # VAD and turn detection are used to determine when the user is speaking and when the agent should respond
        # See more at https://docs.livekit.io/agents/build/turns
        turn_detection=MultilingualModel(),
        vad=vad,
        # allow the LLM to generate a response while waiting for the end of turn
        # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
        preemptive_generation=False,
    )

    # To use a realtime model instead of a voice pipeline, use the following session setup instead.
    # (Note: This is for the OpenAI Realtime API. For other providers, see https://docs.livekit.io/agents/models/realtime/))
    # 1. Install livekit-agents[openai]
    # 2. Set OPENAI_API_KEY in .env.local
    # 3. Add `from livekit.plugins import openai` to the top of this file
    # 4. Use the following session setup instead of the version above
    # session = AgentSession(
    #     llm=openai.realtime.RealtimeModel(voice="marin")
    # )

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/models/avatar/
    # avatar = hedra.AvatarSession(
    #   avatar_id="...",  # See https://docs.livekit.io/agents/models/avatar/plugins/hedra
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Start the session, which initializes the voice pipeline and warms up the models
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: (
                    noise_cancellation.BVCTelephony()
                    if params.participant.kind
                    == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
                    else noise_cancellation.BVC()
                ),
            ),
        ),
    )

if __name__ == "__main__":
    cli.run_app(server)
