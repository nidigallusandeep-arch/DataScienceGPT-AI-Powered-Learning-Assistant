(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const button = $("voice-chat"), mic = $("dictate");
  const input = $("question"), status = $("dictation-status");
  const synth = window.speechSynthesis;

  const supported = !!(
    synth && window.SpeechSynthesisUtterance
  );

  const locales = {
    "English": "en-IN",
    "Telugu": "te-IN",
    "Hindi": "hi-IN",
    "English + Telugu": "en-IN"
  };

  if (!button || !mic || !input || !status) return;
  if (supported) synth.getVoices();

  let enabled = false, waiting = false, playing = false;
  let pending = null, serial = 0, utterance = null, timer;

  function show(text) {
    status.textContent = text;
    status.hidden = !text;
  }

  function render() {
    const active = enabled || waiting || playing;

    button.textContent =
      active ? "Stop voice" : "Voice chat";

    button.setAttribute("aria-pressed", String(active));
    button.classList.toggle("voice-active", active);
  }

  function stop(text = "") {
    enabled = waiting = playing = false;
    pending = null;
    serial++;

    clearTimeout(timer);

    if (supported) synth.cancel();

    utterance = null;
    window.DSGPTDictation?.cancel();

    render();
    show(text);
  }

  function clean(text, language) {

    const codeNote = language === "Telugu"
      ? "కోడ్ స్క్రీన్‌పై ఉంది."
      : language === "Hindi"
      ? "कोड स्क्रीन पर है।"
      : "The code is shown on the screen.";

    return String(text)
      .replace(/```[\s\S]*?```/g, " " + codeNote + " ")
      .replace(/\[S\d+(?:\s*[,;]\s*S\d+)*\]/gi, "")
      .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
      .replace(/^[\s|:\-]+$/gm, "")
      .replace(/[|]/g, ", ")
      .replace(/^[#>]+\s*/gm, "")
      .replace(/[*_`]/g, "")
      .replace(/https?:\/\/\S+/g, "")
      .replace(/\s+/g, " ").trim();
  }

  function chunks(text) {
    const result = [];

    while (text.length > 200) {
      let n = text.lastIndexOf(" ", 200);

      if (n < 50) n = 200;

      result.push(text.slice(0,n).trim());
      text = text.slice(n).trim();
    }

    if (text) result.push(text);

    return result;
  }

  function finish(turn, answer) {

    if (!turn || turn.id !== serial) return;

    waiting = false;

    if (!supported)
      return stop("Text-to-speech is not supported.");

    if (!answer ||
        answer.status !== "complete" ||
        !answer.content)
      return stop("No completed answer to speak.");

    const lang = locales[turn.language] || "en-IN";

    const parts = chunks(
      clean(answer.content, turn.language)
    );

    if (!parts.length)
      return stop("No text to speak.");

    playing = true;
    render();

    const voices = synth.getVoices();

    const voice = voices.find(
      v => v.lang.toLowerCase() === lang.toLowerCase()
    ) || voices.find(
      v => v.lang.split("-")[0] === lang.split("-")[0]
    );

    let index = 0;

    function next() {

      if (turn.id !== serial || !playing) return;

      if (index >= parts.length) {

        playing = false;
        utterance = null;

        render();
        show("");

        if (enabled && turn.repeat) {

          setTimeout(() => {

            if (turn.id !== serial || !enabled)
              return;

            if (
              !input.disabled &&
              !document.hidden &&
              !input.value.trim()
            ) {
              mic.click();
            } else {
              stop("Voice chat paused. Tap Voice chat to resume.");
            }

          }, 400);
        }

        return;
      }

      try {

        show("Starting audio…");

        const u = new SpeechSynthesisUtterance(
          parts[index++]
        );

        utterance = u;
        u.lang = lang;
        u.rate = 0.95;
        u.volume = 1;

        if (voice) u.voice = voice;

        const current = () =>
          turn.id === serial && utterance === u;

        u.onstart = () => {

          if (!current()) return;

          clearTimeout(timer);
          show("Speaking…");
        };

        u.onend = () => {

          if (!current()) return;

          clearTimeout(timer);
          next();
        };

        u.onerror = e => {

          if (current()) {
            stop("Audio error: " + (e.error || "unknown"));
          }
        };

        timer = setTimeout(() => {

          if (current()) {
            stop("Audio did not start. Try Read aloud or check sound settings.");
          }

        }, 10000);

        synth.resume();
        synth.speak(u);

      } catch (e) {
        stop("Audio could not start: " + e.message);
      }
    }

    next();
  }

  window.DSGPTVoice = {

    mark(language) {

      if (!supported) return;

      pending = {
        id: ++serial,
        language,
        repeat: enabled
      };

      waiting = true;
      render();
    },

    claim() {
      const turn = pending;
      pending = null;
      return turn;
    },

    finish,

    read(answer, language) {
      stop();

      finish(
        {id: ++serial, language, repeat: false},
        answer
      );
    },

    cancel() {
      if (enabled || waiting || playing) stop();
    },

    recognitionFailed() {
      enabled = waiting = playing = false;
      pending = null;
      serial++;
      render();
    }
  };

  button.addEventListener("click", () => {

    if (enabled || waiting || playing)
      return stop();

    if (
      !supported ||
      !(window.SpeechRecognition ||
        window.webkitSpeechRecognition)
    ) {
      return show("Try a browser with speech recognition and text-to-speech.");
    }

    if (input.disabled)
      return show("Wait for the current answer.");

    stop();
    enabled = true;

    const language =
      $("sidebar-language")?.value || "English";

    const greetings = {
      "English": "Hello! Ask me a question.",
      "Telugu": "నమస్కారం! మీ ప్రశ్న అడగండి.",
      "Hindi": "नमस्ते! अपना सवाल पूछिए।"
    };

    finish(
      {id: ++serial, language, repeat: true},
      {
        status: "complete",
        content: greetings[language] || greetings.English
      }
    );
  });

  mic.addEventListener("click", () => {
    if (playing) stop();
  }, true);

  input.addEventListener("input", e => {
    if (e.isTrusted &&
        (enabled || waiting || playing)) stop();
  });

  $("sidebar-language")?.addEventListener(
    "change", () => stop()
  );

  window.addEventListener(
    "pagehide", () => stop()
  );

  document.addEventListener(
    "visibilitychange",
    () => {if(document.hidden) stop();}
  );

  render();

})();
