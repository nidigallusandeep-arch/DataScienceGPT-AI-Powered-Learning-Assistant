/* Optional browser speech. Only starts after a user gesture. */
"use strict";
(()=>{
 const recog=window.SpeechRecognition||window.webkitSpeechRecognition;
 let listening=null,continuous=false,transcript="",cancelled=false,speaking=false;
 const mic=$("mic"),toggle=$("voice-chat"),status=$("voice-status");
 function note(text){status.textContent=text||"";status.hidden=!text;}
 function locale(){return state.settings.language==="Telugu"?"te-IN":state.settings.language==="Hindi"?"hi-IN":"en-IN";}
 function stopListening(){if(listening){cancelled=true;try{listening.abort();}catch{}listenOff();}}
 function listenOff(){listening=null;mic.classList.remove("listening");mic.setAttribute("aria-label","Dictate question");}
 function clean(text){return String(text).replace(/```[\s\S]*?```/g," Code example is available in the chat. ").replace(/\[S\d+(?:,\s*S\d+)*\]/g,"").replace(/[#*`_]/g,"").slice(0,5000);}
 function stopSpeaking(){if(window.speechSynthesis)window.speechSynthesis.cancel();speaking=false;}
 function stopAll(){continuous=false;toggle.setAttribute("aria-pressed","false");toggle.textContent="Voice chat";stopListening();stopSpeaking();note("");renderComposer();}
 function read(text,done){
  if(!window.speechSynthesis||!window.SpeechSynthesisUtterance){note("Read aloud is not supported in this browser.");if(done)stopAll();return;}
  stopSpeaking();const speech=new SpeechSynthesisUtterance(clean(text));speech.lang=locale();speech.rate=.9;
  const voices=window.speechSynthesis.getVoices();
  const voice=voices.find(v=>v.lang.toLowerCase()===speech.lang.toLowerCase()&&/natural|enhanced|neural/i.test(v.name))||voices.find(v=>v.lang.toLowerCase()===speech.lang.toLowerCase())||voices.find(v=>v.lang.split("-")[0]===speech.lang.split("-")[0]);
  if(voice)speech.voice=voice;else if(locale()!=="en-IN"){note("No matching language voice is installed; read aloud may be unavailable.");if(done)stopAll();return;}
  speaking=true;note("Reading the answer aloud…");
  speech.onend=()=>{speaking=false;note("");if(done&&continuous)begin();};
  speech.onerror=()=>{speaking=false;if(continuous)stopAll();note("Audio playback failed. Check browser audio permissions and installed voices.");};
  window.speechSynthesis.speak(speech);
 }
 function begin(){
  if(!recog){stopAll();note("Voice recognition is unavailable here. Try Chrome or type your question.");return;}
  if(activeBusy()||listening||speaking)return;
  cancelled=false;transcript="";
  let instance;
  try{instance=new recog();}catch{stopAll();note("Voice recognition could not start.");return;}
  listening=instance;instance.lang=locale();instance.continuous=false;instance.interimResults=true;
  mic.classList.add("listening");mic.setAttribute("aria-label","Stop dictation");note("Listening… speak your question.");
  instance.onresult=e=>{
   if(listening!==instance)return;
   let interim="";
   for(let i=e.resultIndex;i<e.results.length;i++){if(e.results[i].isFinal)transcript+=e.results[i][0].transcript;else interim+=e.results[i][0].transcript;}
   $("question").value=(transcript+interim).slice(0,4000);resizeInput();renderComposer();
  };
  instance.onerror=e=>{if(listening!==instance)return;cancelled=true;listenOff();if(continuous)stopAll();note("Microphone unavailable ("+e.error+"). Check browser permission or type instead.");};
  instance.onend=()=>{if(listening!==instance)return;listenOff();if(cancelled)return;const q=transcript.trim();if(q){$("question").value=q.slice(0,4000);$("composer").requestSubmit();}else{if(continuous)stopAll();note("No speech detected. Click the microphone to try again.");}};
  try{instance.start();}catch{listenOff();stopAll();note("Microphone could not start. Check browser settings.");}
 }
 mic.onclick=()=>{if(listening){stopListening();note("Dictation stopped. You can send the typed text.");}else begin();};
 toggle.onclick=()=>{if(continuous){stopAll();return;}continuous=true;toggle.setAttribute("aria-pressed","true");toggle.textContent="End voice";begin();};
 window.DSGPTVoice={
  get active(){return continuous;},
  beforeSend(){stopListening();stopSpeaking();if(continuous)note("Generating your answer…");else note("");},
  afterAnswer(m){if(!continuous)return;if(m?.status==="done"&&m.content)read(m.content,true);else{stopAll();note("Voice chat paused. Retry or speak again.");}},
  read: text=>read(text,false),
  stop:stopAll
 };
})();
