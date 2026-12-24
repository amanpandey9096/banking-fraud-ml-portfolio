// Run with Node.js. Executes the real dashboard script with a minimal DOM stub.
// Native browser validation/layout is not tested by this harness.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const {test} = require('node:test');

function load(file) {
  const html = fs.readFileSync(file, 'utf8');
  const elements = new Map();
  function makeElement(id) {
    return { id, value:'', textContent:'', className:'', style:{}, children:[], handlers:{},
      addEventListener(type, fn) {this.handlers[type] = fn},
      append(...items){this.children.push(...items)},
      replaceChildren(...items){this.children=items},
      checkValidity(){return ['amount','count','device','distance','age'].every(id=>elements.get(id).value!=='')}
    }
  }
  const document = {getElementById(id){if(!elements.has(id)) elements.set(id,makeElement(id));return elements.get(id)},createElement:()=>makeElement('')};
  for(const [id,value] of Object.entries({amount:'55',count:'2',device:'0',distance:'8',age:'730'})) document.getElementById(id).value=value;
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  vm.runInNewContext(script,{document,Math,Number});
  return {get:document.getElementById, html};
}
test('edited or invalid transaction must not show previous score',()=>{
  const {get}=load('index.html');
  get('risk').onclick();
  assert.match(get('verdict').textContent,/FLAG FOR REVIEW/);
  get('amount').value='';
  get('form').handlers.input?.({});
  assert.equal(get('score').textContent,'—');
  assert.equal(get('contributions').children.length,0);
  get('form').onsubmit({preventDefault(){}});
  assert.equal(get('score').textContent,'—');
  get('amount').value='85';
  get('form').handlers.input?.({});
  get('form').onsubmit({preventDefault(){}});
  assert.notEqual(get('score').textContent,'—');
  get('normal').onclick();
  assert.match(get('verdict').textContent,/BELOW REVIEW/);
});
