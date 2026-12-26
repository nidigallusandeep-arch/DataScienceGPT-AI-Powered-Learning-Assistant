(() => {
  "use strict";

  const mic = document.getElementById("dictate");
  const input = document.getElementById("question");
  const form = document.getElementById("composer");
  const status = document.getElementById("dictation-status");
  const language = document.getElementById("sidebar-language");

  if (!mic || !input || !form || !status) return;

  const SpeechRecognition =
    window.SpeechRecognition ||
    window.webkitSpeechRecognition;

  const locales = {
    "English": "en-IN",
    "Telugu": "te-IN",
    "Hindi": "hi-IN",
    "English + Telugu": "en-IN"
  };

  let current = null;
  let writing = false;

  function message(text) {
    status.textContent = text;
    status.hidden = !text;
  }

  function pressed(value) {

    mic.setAttribute(
      "aria-pressed",
      String(value)
    );

    mic.setAttribute(
      "aria-label",
      value ? "Stop and send" : "Dictate message"
    );

    mic.title = value
      ? "Stop and send"
      : "Dictate message";

    mic.classList.toggle("listening", value);

  }

  function cancel() {

    if (!current) return;

    const old = current;

    current = null;

    pressed(false);
    message("");

    try {
      old.abort();
    } catch {}

  }

  function sync() {

    mic.disabled = input.disabled;

    if (input.disabled) {
      cancel();
    }

  }

  mic.addEventListener("click", () => {

    if (input.disabled) return;

    if (!SpeechRecognition) {

      message(
        "Voice dictation is unavailable in this browser. " +
        "Try a supported Chrome or Edge browser."
      );

      return;

    }

    if (current) {

      message("Finishing dictation…");

      try {
        current.stop();
      } catch {
        cancel();
      }

      return;

    }

    let speech;

    try {

      speech = new SpeechRecognition();

    } catch {

      message("Voice recognition could not start.");
      return;

    }

    const original = input.value.trimEnd();

    const maxLength = input.maxLength > 0
      ? input.maxLength
      : 4000;

    current = speech;
    let finalReceived = false;

    speech.lang =
      locales[language?.value] || "en-IN";

    speech.continuous = false;
    speech.interimResults = true;
    speech.maxAlternatives = 1;

    pressed(true);

    message(
      "Starting microphone… Allow access if prompted."
    );

    speech.onstart = () => {

      if (current !== speech) return;

      message(
        "Listening… Pause to send automatically. " +
        "Your browser's speech service may process audio."
      );

    };

    speech.onresult = event => {

      if (current !== speech || input.disabled) {
        return;
      }

      finalReceived = finalReceived || Array.from(event.results).some(
        result => result.isFinal && result[0]?.transcript?.trim()
      );

      const transcript = Array.from(event.results)

        .map(
          result => result[0]?.transcript || ""
        )

        .join(" ")
        .trim();

      const draft = [original, transcript]
        .filter(Boolean)
        .join(" ");

      writing = true;

      try {

        input.value = draft.slice(0, maxLength);

        input.dispatchEvent(
          new Event("input", {
            bubbles: true
          })
        );

      } finally {

        writing = false;

      }

      if (draft.length >= maxLength) {

        try {
          speech.stop();
        } catch {
          cancel();
        }

      }

    };

    speech.onerror = event => {
      if (current === speech) window.DSGPTVoice?.recognitionFailed();

      if (current !== speech) return;

      current = null;
      pressed(false);

      const errors = {

        "not-allowed":
          "Microphone permission denied. " +
          "Allow microphone access in browser settings.",

        "service-not-allowed":
          "Speech recognition is blocked or unavailable.",

        "audio-capture":
          "No working microphone found.",

        "no-speech":
          "No speech detected. Please try again.",

        "network":
          "Speech recognition network error.",

        "language-not-supported":
          "Selected language is not supported."

      };

      message(
        errors[event.error] ||
        "Dictation stopped. Please try again."
      );

    };

    speech.onspeechend = () => {

      if (current !== speech) return;

      message("Processing speech…");

      try {
        speech.stop();
      } catch {}

    };

    speech.onend = () => {

      if (current !== speech) return;

      current = null;

      pressed(false);
      message("");

      // Voice auto-send
      if (
        finalReceived &&
        input.value.trim() &&
        !input.disabled
      ) {

        window.DSGPTVoice?.mark(language?.value || "English");
        form.requestSubmit();
      } else { window.DSGPTVoice?.recognitionFailed(); }

    };

    try {

      speech.start();

    } catch {

      current = null;

      pressed(false);

      message(
        "Could not access microphone. Check permission."
      );

    }

  });

  input.addEventListener("input", () => {

    if (!writing) {
      cancel();
    }

  });

  form.addEventListener("submit", cancel, true);

  language?.addEventListener("change", cancel);

  new MutationObserver(sync).observe(input, {

    attributes: true,

    attributeFilter: ["disabled"]

  });

  window.addEventListener("pagehide", cancel);

  document.addEventListener(
    "visibilitychange",
    () => {

      if (document.hidden) {
        cancel();
      }

    }
  );

  window.DSGPTDictation = {cancel};
  sync();

})();
