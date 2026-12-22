// An aio app (from a copy of aio named by `AIO_DENO_SRC`) calling aipro with aio's own `peer()`,
// as the apps that use aipro do. Run by tests/suite/compat.rs (`deno run <copy of this> <aio src>
// <app id> <out>`, beside an empty App.tsx); each step it saw is a JSON line in <out>.
const [src, appId, out] = Deno.args;
const root = src.replaceAll("\\", "/").replace(/^(?!\/)/, "/");
const { aio, cell } = await import(`file://${root}/../mod.ts`);
const { peer } = await import(`file://${root}/server-entry.ts`);

const say = (step: string, v: unknown) =>
  Deno.writeTextFileSync(out, JSON.stringify({ step, v }) + "\n", { append: true });
const MODEL = "music/echo";

async function run() {
  const p = await peer("aipro", { ackTimeoutMs: 10_000 });
  // The pool lists the stand-in engine's model on its first probe.
  for (const end = Date.now() + 30_000; ; await new Promise((r) => setTimeout(r, 200))) {
    const ms: { id: string }[] = await p.call("broker", "models"); // its task left out
    if (ms.some((m) => m.id === MODEL)) break;
    if (Date.now() > end) throw new Error("the stand-in's model never showed");
  }
  const caps: { task: string; now: boolean }[] = await p.call("broker", "capabilities");
  say("capabilities", caps.find((c) => c.task === "text.chat")?.now);
  const models: { id: string }[] = await p.call("broker", "models", "text.chat");
  say("models", models.map((m) => m.id).filter((id) => id.startsWith("music/")));

  const s = p.stream("broker", "ask", appId, { model: MODEL, strict: true }, {
    v: 1,
    id: "e1",
    input: { text: "one two three" },
  });
  const t0 = Date.now();
  let first = -1;
  const chunks: { type: string }[] = [];
  for await (const c of s) {
    if (first < 0 && c.type === "delta") first = Date.now() - t0;
    chunks.push(c);
  }
  const r = await s.result;
  const end = Date.now() - t0;
  say("ask", { chunks, ok: r.ok, output: r.output, model: r.served?.model, first, end });
  say("pause", await p.call("broker", "pause", "e1", true));

  const g = await p.call("broker", "connect", appId, { model: MODEL }, "interactive");
  say("connect", { ok: g.ok, model: g.lease?.served?.model });
  const ran = await p.call("broker", "run", g.lease.id, { v: 1, input: { text: "hi" } });
  say("run", { ok: ran.ok, output: ran.output });
  await p.call("broker", "release", g.lease.id);
  say("release", true);
  const no = await p.call("broker", "ask", "someone-else", { task: "text" }, { v: 1, input: { text: "x" } }, null)
    .then(() => "admitted", (e: Error) => e.message);
  say("as another", no);
  const panel = await p.call("broker", "set_max_parallel", 9).then(() => "admitted", (e: Error) => e.message);
  say("panel", panel);
  const d = await p.describe();
  say("describe", Object.keys(d.cells.broker?.methods ?? {}).sort());
  // aio's documented short forms leave a trailing optional argument out.
  const short = await Promise.all([
    p.call("broker", "models"),
    p.call("broker", "ask", appId, { model: MODEL }, { v: 1, input: { text: "x" } }),
  ]).then(() => "served", (e: Error) => e.message);
  say("short form", short);
  // A lease held as the app goes: aipro ends it then (dropApp), not at its TTL.
  const kept = await p.call("broker", "connect", appId, { model: MODEL }, "interactive");
  say("held", kept.ok);
  p.close();
  say("closed", true);
}

await aio.run({
  appId,
  cells: [cell("idle", { state: {}, methods: {} })],
  client: "electron",
  persist: false,
  onStart: () => {
    run().catch((e) => say("error", String(e?.stack ?? e)));
  },
});
