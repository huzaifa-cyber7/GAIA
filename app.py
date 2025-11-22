import streamlit as st
import textwrap, re, time, os, tempfile, io
import pyttsx3

# Try importing speech_recognition safely
try:
    import speech_recognition as sr
    SPEECH_AVAILABLE = True
except ImportError:
    SPEECH_AVAILABLE = False

from ctransformers import AutoModelForCausalLM

# ================================================================
# CONFIG
# ================================================================
st.set_page_config(
    page_title="GAIA — Inner Voice of Earth",
    page_icon="🌍",
    layout="centered",
)

MODEL_PATH = "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
BACKGROUND_HTML = "assets/background.html"  # Your background file

# ================================================================
# BACKGROUND HTML LOADER
# ================================================================
def load_html_background(file_path: str):
    """Embed custom HTML background behind Streamlit app."""
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            html_code = f.read()
        # Force background to cover entire screen
        st.markdown(
            f"""
            <div style="position: fixed; top:0; left:0; width:100%; height:100%; z-index:-1;">
                {html_code}
            </div>
            <style>
            .stApp {{
                background: transparent !important;
                color: white;
                text-shadow: 0 0 8px #00ffaa;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("Background file not found. Please check assets/background.html")

# Load your chemistry + artology background
load_html_background(BACKGROUND_HTML)

# ================================================================
# MODEL LOADING (GGUF LOCAL)
# ================================================================
@st.cache_resource
def load_model():
    try:
        st.info("🚀 Loading GAIA model (Mistral 7B Instruct - local)... please wait.")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            model_type="mistral",
            gpu_layers=0  # Set >0 if GPU support is available
        )
        return model
    except Exception as e:
        st.error(f"⚠️ Model load failed: {e}")
        st.stop()

model = load_model()

# ================================================================
# HELPER FUNCTIONS
# ================================================================
def split_lines(text):
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) < 6:
        fragments = re.split(r"(?<=[.!?])\s+", text)
        lines = [f.strip() for f in fragments if f.strip()][:6]
    while len(lines) < 6:
        lines.append("—")
    return lines[:6]

def build_prompt(question):
    return textwrap.dedent(f"""
    You are GAIA, Earth's poetic chemist AI — the Inner Voice of Earth.
    Answer any Earth-related question in EXACTLY 6 lines.
    Lines 1–3: poetic, artistic, metaphorical (nature, emotion, color).
    Lines 4–6: scientific and chemical (molecules, reactions, processes).
    Be coherent even if question has spelling mistakes.
    Question: {question}
    Answer:
    """)

def generate_answer(question):
    prompt = build_prompt(question)
    output = ""
    for text in model(prompt, stream=True):
        output += text
    lines = split_lines(output)
    return "\n".join(lines)

def speak_text(text):
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)
        engine.setProperty("volume", 1.0)
        voices = engine.getProperty("voices")
        if len(voices) > 1:
            engine.setProperty("voice", voices[1].id)
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        st.error(f"Speech engine error: {e}")

def voice_input():
    """
    Capture voice from the system microphone with sensible timeouts and
    error handling so the Streamlit app doesn't hang.
    Returns transcribed text or empty string on failure/timeout.
    """
    if not SPEECH_AVAILABLE:
        st.warning("🎤 Speech recognition unavailable (PyAudio or speech_recognition not installed).")
        return ""

    recognizer = sr.Recognizer()
    # Check available microphones first to fail fast
    try:
        mic_list = sr.Microphone.list_microphone_names()
    except Exception as e:
        st.error(f"Unable to access microphone devices: {e}")
        return ""

    if not mic_list:
        st.error("No microphone devices found on this system.")
        return ""

    # Use a small timeout and phrase_time_limit to avoid indefinite blocking
    timeout_seconds = 5  # maximum seconds to wait for phrase to start
    phrase_limit = 8     # maximum seconds for the spoken phrase

    try:
        with sr.Microphone() as source:
            # optional: quickly adapt to ambient noise (short duration)
            try:
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
            except Exception:
                # non-fatal if adjustment fails
                pass

            st.info(f"🎤 Listening... (waiting up to {timeout_seconds}s for speech)")
            try:
                audio = recognizer.listen(source, timeout=timeout_seconds, phrase_time_limit=phrase_limit)
            except sr.WaitTimeoutError:
                st.warning("No speech detected (listening timed out). Try again or use the text box.")
                return ""

        # Try recognition with Google's free recognizer; network required
        try:
            text = recognizer.recognize_google(audio)
            st.success(f"You said: {text}")
            return text
        except sr.UnknownValueError:
            st.warning("Could not understand audio. Please try again.")
            return ""
        except sr.RequestError as e:
            st.error(f"Speech recognition request failed: {e}")
            return ""

    except OSError as e:
        # Common when microphone device is busy or unavailable
        st.error(f"Microphone error: {e}")
        return ""
    except Exception as e:
        st.error(f"Voice input failed: {e}")
        return ""

# ================================================================
# INTERFACE
# ================================================================
st.markdown("<h2 style='text-align:center;'>🌎 GAIA — Inner Voice of Earth</h2>", unsafe_allow_html=True)
st.caption("A poetic + chemical interpreter of Earth’s hidden language 🌿⚗️")


# --- Use session state to persist user_query ---
if 'user_query' not in st.session_state:
    st.session_state['user_query'] = ""

col1, col2 = st.columns(2)
with col1:
    use_voice = st.toggle("🎙️ Voice Mode", value=False)

if use_voice:
    if st.button("🎧 Speak to GAIA"):
        speak_text("Hey, I am GAIA — how can I help you?")
        voice_text = voice_input()
        if voice_text:
            st.session_state['user_query'] = voice_text
    # Fallback: allow uploading a recorded audio file (wav/mp3/m4a/ogg/flac)
    uploaded_audio = st.file_uploader("Or upload an audio recording:", type=["wav","mp3","m4a","ogg","flac"])
    if uploaded_audio is not None:
        try:
            # Save uploaded file to a temp file and transcribe using speech_recognition
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_audio.name)[1]) as tmp:
                tmp.write(uploaded_audio.read())
                tmp_path = tmp.name

            recognizer = None
            if SPEECH_AVAILABLE:
                try:
                    recognizer = sr.Recognizer()
                    with sr.AudioFile(tmp_path) as source:
                        audio_data = recognizer.record(source)
                    try:
                        text = recognizer.recognize_google(audio_data)
                        st.success(f"Transcribed uploaded audio: {text}")
                        st.session_state['user_query'] = text
                    except sr.UnknownValueError:
                        st.warning("Could not understand uploaded audio.")
                    except sr.RequestError as e:
                        st.error(f"Speech recognition request failed: {e}")
                except Exception as e:
                    st.error(f"Failed to process uploaded audio: {e}")
            else:
                st.warning("Speech recognition library not available to transcribe uploaded audio.")
        finally:
            # attempt to remove temp file if it exists
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
else:
    text = st.text_area("💬 Ask GAIA:", value=st.session_state['user_query'], placeholder="e.g., Why does rain smell so fresh?", height=100)
    st.session_state['user_query'] = text

user_query = st.session_state['user_query']

# ================================================================
# GENERATE ANSWER
# ================================================================

# Only enable Ask button if there is a query
ask_disabled = not user_query.strip()
if st.button("Ask 🌿", disabled=ask_disabled):
    try:
        start = time.time()
        with st.spinner("🌌 GAIA is composing her poetic response..."):
            ans = generate_answer(user_query)
        elapsed = round(time.time() - start, 2)
        st.text_area("🌍 GAIA’s Answer:", value=ans + f"\n\n⏱ {elapsed}s", height=250)
        speak_text("Here is my reflection.")
        speak_text(ans)
    except Exception as e:
        st.error(f"An error occurred while generating the answer: {e}")

st.markdown("---")
st.caption("Created with ❤️ by Huzaifa Usman")

