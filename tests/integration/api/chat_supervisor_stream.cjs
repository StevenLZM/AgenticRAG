"use strict";
const assert = require("node:assert/strict"), path = require("node:path");
const {createChatApi} = require(path.join(process.argv[2], "chat-api.js"));
const {answerPresentation} = require(path.join(process.argv[2], "chat-view.js"));
const encoder = new TextEncoder();
const base = {run_id:"r", thread_id:"s", status:"running", answer_protocol_version:"answer-v2"};
const answer = {protocol_version:"answer-v2", epoch:1, seq:0, text:"", stream_status:"frozen", faithfulness:"pending", mode:"full", evidence_ids:[]};
let streamController, observedPrefix;
const prefix = new Promise(resolve => { observedPrefix = resolve; });
const updates = [];
const terminal = {...base, status:"completed", answer:{...answer, seq:3, text:"first second", stream_status:"completed", faithfulness:"failed"}};
function frame(seq, type, data) { return encoder.encode(`id: 1:${seq}\nevent: ${type}\ndata: ${JSON.stringify({run_id:"r",epoch:1,seq,...data})}\n\n`); }
const api = createChatApi({fetchImpl:async(url, options)=> {
  if (!url.endsWith("events")) return new Response(JSON.stringify({...base,answer}));
  assert.equal(options.headers["Last-Event-ID"], "1:0");
  return new Response(new ReadableStream({start(c){ streamController=c; c.enqueue(frame(1,"answer.delta",{text:"first",mode:"full"})); }}));
}});
const task = api.watchRun({runId:"r", onRun:run=>{updates.push(run);if(run.answer?.text==="first")observedPrefix();}});
(async()=>{
  await prefix;
  assert.equal(updates.at(-1).status,"running");
  assert.match(answerPresentation(updates.at(-1)).text,/核验中/);
  streamController.enqueue(frame(1,"answer.delta",{text:"duplicate"}));
  streamController.enqueue(frame(2,"answer.delta",{text:" second"}));
  streamController.enqueue(frame(3,"answer.completed",{run:terminal}));
  streamController.close();
  await task;
  assert.equal(updates.at(-1).answer.text,"first second");
  assert.match(answerPresentation(updates.at(-1)).text,/核验未通过/);
  assert(!updates.some(r=>r.answer?.text?.includes("duplicate")));

  const v3 = {...base, answer_protocol_version:"answer-v3"};
  const chat = {...v3, status:"completed", answer:{...answer, protocol_version:"answer-v3", seq:3, text:"你好", stream_status:"completed", mode:"chat", faithfulness:"not_applicable"}};
  const messages = [];
  const apiV3 = createChatApi({fetchImpl:async(url, options)=>{
    if (!url.endsWith("events")) return new Response(JSON.stringify(v3));
    assert.equal(options.headers["Last-Event-ID"], "1:0");
    return new Response(new ReadableStream({start(c){
      c.enqueue(frame(1,"answer.delta",{text:"你好",mode:"chat"}));
      c.enqueue(frame(1,"answer.delta",{text:"重复",mode:"chat"}));
      c.enqueue(frame(2,"answer.text_completed",{faithfulness:"not_applicable"}));
      c.enqueue(frame(3,"answer.completed",{run:chat}));
      c.close();
    }}));
  }});
  await apiV3.watchRun({runId:"r",onRun:run=>{if(run.answer)messages.push(run);}});
  assert.deepEqual(messages.map(r=>[r.answer.protocol_version,r.answer.text]),[["answer-v3","你好"],["answer-v3","你好"]]);
  for (const message of messages) assert.deepEqual(answerPresentation(message),{text:"你好",hasSources:false});
  const display = fields => answerPresentation({...chat,answer:{...chat.answer,...fields}});
  assert.equal(display({mode:"clarification"}).text,"你好");
  assert.match(display({mode:"user_input"}).text,/依据用户输入/);
  assert.match(display({mode:"user_input",stream_status:"interrupted"}).text,/已中断/);
  assert.deepEqual(display({mode:"full",faithfulness:"passed",evidence_ids:["e1"]}),{text:"你好\n\n答案核验通过",hasSources:true});
  console.log("supervisor streaming browser contracts passed");
})().catch(error=>{console.error(error);process.exitCode=1;});
