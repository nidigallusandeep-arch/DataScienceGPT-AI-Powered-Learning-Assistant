const fs=require("fs"),vm=require("vm"),assert=require("assert"),path=require("path");
const nodes=new Map();
function node(id){if(!nodes.has(id))nodes.set(id,{id,value:"",hidden:false,disabled:false,textContent:"",attrs:{},classList:{add(){},remove(){}},setAttribute(k,v){this.attrs[k]=v;}});return nodes.get(id);}
let instances=[],spoken=[],submissions=0,busy=false;
class Recognition{
 constructor(){instances.push(this);}
 start(){}
 abort(){this.onend?.();}
}
class Utterance{constructor(text){this.text=text;}}
node("composer").requestSubmit=()=>{submissions++};
const synth={getVoices:()=>[{lang:"en-IN",name:"Natural Indian English"}],cancel(){},speak(u){spoken.push(u);}};
const window={SpeechRecognition:Recognition,SpeechSynthesisUtterance:Utterance,speechSynthesis:synth};
const context={window,$:node,state:{settings:{language:"English"}},activeBusy:()=>busy,resizeInput(){},renderComposer(){},SpeechSynthesisUtterance:Utterance};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(__dirname,"../cloud_ui/voice.js"),"utf8"),context);
node("voice-chat").onclick();
assert(window.DSGPTVoice.active);
assert(instances.length===1);
const speech=instances[0];
const result=[{transcript:"Explain Python"}];result.isFinal=true;
speech.onresult({resultIndex:0,results:[result]});
speech.onend();
assert.equal(submissions,1);
window.DSGPTVoice.beforeSend();
window.DSGPTVoice.afterAnswer({status:"done",content:"Python is a programming language."});
assert.equal(spoken.length,1);
spoken[0].onend();
assert.equal(instances.length,2);
node("voice-chat").onclick();
assert(!window.DSGPTVoice.active);
window.DSGPTVoice.read("Test read aloud");
assert.equal(spoken.length,2);
console.log("PASS: simulated voice dictation, auto-submit, speech playback, continuous restart and stop.");
