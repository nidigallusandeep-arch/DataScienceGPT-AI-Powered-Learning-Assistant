// Test the real frontend Markdown renderer using a tiny DOM harness.
// No HTML is passed to innerHTML. This is not a browser-layout test.
const fs=require("fs"),vm=require("vm"),assert=require("assert");
const marked=require("../cloud_ui/vendor/marked.umd.js");
class Node {
 constructor(tag="",text=""){this.tag=tag;this.children=[];this.className="";this._text=text;this.attrs={};}
 append(...nodes){this.children.push(...nodes);}
 addEventListener(name,fn){this[name]=fn;}
 setAttribute(k,v){this.attrs[k]=v;}
 get textContent(){return this._text+this.children.map(n=>typeof n==="string"?n:n.textContent).join("");}
 set textContent(value){this._text=String(value);this.children=[];}
 find(tag){return [ ...(this.tag===tag?[this]:[]), ...this.children.flatMap(n=>typeof n==="string"?[]:n.find(tag)) ];}
}
const document={createElement:tag=>new Node(tag),createTextNode:text=>new Node("#text",String(text)),createDocumentFragment:()=>new Node("#fragment")};
let copied=null;
const code=fs.readFileSync(require("path").join(__dirname,"../cloud_ui/app.js"),"utf8");
const a=code.slice(code.indexOf("function el("),code.indexOf("let toastTimer;"));
const b=code.slice(code.indexOf("const keywords="),code.indexOf("function sourcePanel("));
const source=code.slice(code.indexOf("function sourcePanel("),code.indexOf("function typing("));
const context={document,marked,copyText:value=>{copied=value;}};
vm.createContext(context);
vm.runInContext(a+b+source,context);
const render=context.markdown;
const fixture=["# Python overview","","**Readable** and _simple_. [S1]","","```python","def example():","    return 42","```","","|A|B|","|---|---|","|1|2|","","- One","  - Nested","- Two"].join("\n");
const root=render(fixture);
assert(root.find("h1")[0].textContent==="Python overview");
assert(root.find("strong")[0].textContent==="Readable");
assert(root.find("em")[0].textContent==="simple");
assert(root.find("table").length===1);
assert(root.find("ul").length===2);
const codeNode=root.find("code")[0];
assert(codeNode.textContent.includes("return 42"));
assert(codeNode.find("span").some(n=>n.className==="tok-key"));
root.find("button")[0].click();
assert(copied.includes("return 42"));
const html=render("<h1>Welcome to DataScienceGPT</h1>\n<p>Your Personal AI Learning Assistant.</p>\n<script>alert(1)</script>");
assert(html.textContent.includes("Welcome to DataScienceGPT"));
assert(!html.textContent.includes("<h1>"));
assert(!html.textContent.includes("alert(1)"));
assert(html.find("script").length===0);
const bad=render("[Unsafe](javascript:alert(1)) and [Safe](https://example.com)");
assert(bad.find("a").length===1);
assert(bad.find("a")[0].href==="https://example.com");
const panel=context.sourcePanel([{id:"S1",name:"lecture.pdf",page:2,heading:"Example",source:"lecture.pdf (page 2)",text:"**Definition**"}]);
assert(panel.textContent.includes("Page 2"));
assert(panel.find("strong").some(n=>n.textContent==="Definition"));
const partial=render("```sql\nSELECT * FROM students");
assert(partial.find("code").length===1);
console.log("PASS: Markdown headings/emphasis/lists/tables, fenced and partial code, highlighting, code copy, HTML sanitization, safe links, source page rendering");
