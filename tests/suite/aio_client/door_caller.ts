// Apps on another machine (aio, from a copy named by `AIO_DENO_SRC`) using aipro through its door:
// aio's own `peer("https://<host>:<port>", { token })`, as remote apps do. Run by tests/suite/door.rs
// (`deno run <copy of this> <aio src> <door url> <key a> <key b> <shared key> <out>`, DENO_CERT =
// the door's root); each step it saw is a JSON line in <out>. Key a is `a@test`'s, key b `b@test`'s (revoked
// once this says "linked"); its first link closes once <out>.go is there. <cert> is that root.
const [src, url, keyA, keyB, shared, out, cert] = Deno.args;
const root = src.replaceAll("\\", "/").replace(/^(?!\/)/, "/");
const { peer } = await import(`file://${root}/server-entry.ts`);

const say = (step: string, v: unknown) =>
  Deno.writeTextFileSync(out, JSON.stringify({ step, v }) + "\n", { append: true });
const MODEL = "music/echo";
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const refused = (p: Promise<unknown>) => p.then(() => "admitted", (e: Error) => String(e?.message ?? e));

async function run() {
  const p = await peer(url, { token: keyA, ackTimeoutMs: 0 });
  // The pool lists the stand-in engine's model on its first probe.
  for (const end = Date.now() + 30_000; ; await sleep(200)) {
    const ms: { id: string }[] = await p.call("door", "models", null);
    if (ms.some((m) => m.id === MODEL)) break;
    if (Date.now() > end) throw new Error("the stand-in's model never showed");
  }
  const s = p.stream("door", "ask", "a@test", { model: MODEL, strict: true }, {
    v: 1,
    id: "d1",
    input: { text: "one two three" },
  }, null);
  const chunks: unknown[] = [];
  for await (const c of s) chunks.push(c);
  const r = await s.result;
  say("ask", { chunks, ok: r.ok, output: r.output, model: r.served?.model });
  say("as another", await refused(p.call("door", "ask", "b@test", { task: "text" }, { v: 1, input: { text: "x" } }, null)));

  // Another remote app can't cancel this one's request; pause reaches the broker by aio's name.
  const long = p.stream("door", "ask", "a@test", { model: MODEL, strict: true }, {
    v: 1,
    id: "d2",
    input: { text: "w ".repeat(100) },
  }, null);
  const qb = await peer(url, { token: keyB, ackTimeoutMs: 0 });
  await sleep(300);
  const theirs = await refused(qb.call("door", "cancel", "d2"));
  const paused = await p.call("door", "pause", "d2", true).catch((e: Error) => `error: ${e.message}`);
  qb.close();
  for await (const _ of long);
  say("cross", { theirs, paused, ok: (await long.result).ok });

  // Files: no shared disk, so bytes go up and come back over HTTPS, with the key.
  // As aio's aipro documents it (`aipro --help`): the raw bytes, the key as a bearer, no content type.
  const auth = { authorization: `Bearer ${keyA}` };
  const body = new TextEncoder().encode("bytes over the door");
  const post = (headers: Record<string, string>) => fetch(`${url}/upload`, { method: "POST", headers, body });
  const sent = await post(auth);
  const up = await sent.json();
  const back = await fetch(`${url}/blob/${up.id}`, { headers: auth });
  say("blob", { sent: sent.status, up, status: back.status, text: await back.text() });
  const none = await fetch(`${url}/blob/${"0".repeat(64)}`, { headers: auth });
  say("no blob", { status: none.status, body: await none.json() });
  // No key: said to be JSON, so it gets past aio-rs's CSRF rule to the key check.
  const anon = await post({ "content-type": "application/json" });
  await anon.body?.cancel();
  say("no key", anon.status);
  // The door's cap on an uploads' body is checked against the length the client *says*, so no
  // byte of it need cross the wire: raw HTTP over TLS (fetch would send it), the write side
  // closed at once. Past 4 GiB (MAX_UPLOAD): 413 before the handler; over aio's 2 MiB default
  // but under it: the handler gets the bytes (none: an empty body, refused as such).
  const host = new URL(url).host;
  const probe = async (said: number) => {
    const conn = await Deno.connectTls({
      hostname: "127.0.0.1",
      port: Number(new URL(url).port),
      caCerts: [await Deno.readTextFile(cert!)],
    });
    const head = [
      "POST /upload HTTP/1.1",
      `host: ${host}`,
      `authorization: Bearer ${keyA}`,
      "content-type: application/octet-stream",
      `content-length: ${said}`,
      "", "",
    ].join("\r\n");
    await conn.write(new TextEncoder().encode(head));
    await conn.closeWrite();
    let answer = "";
    for (const buf = new Uint8Array(1024); !answer.includes("\r\n\r\n");) {
      const n = await conn.read(buf);
      if (n === null) break;
      answer += new TextDecoder().decode(buf.subarray(0, n));
    }
    conn.close();
    return Number(answer.split(" ")[1]);
  };
  say("over the cap", await probe(4 * 2 ** 30 + 1));
  say("under the cap", await probe(8 * 2 ** 20));

  // A lease held as the app goes: aipro ends it then (dropApp), not at its TTL.
  const g = await p.call("door", "connect", "a@test", { model: MODEL }, "interactive");
  say("held", g.ok);
  while (!(await Deno.stat(`${out}.go`).then(() => true, () => false))) await sleep(50); // seen held
  p.close();
  say("closed", true);

  say("wrong key", await refused(peer(url, { token: "0".repeat(64) })));
  say("shared key", await refused(peer(url, { token: shared })));

  const q = await peer(url, { token: keyB, ackTimeoutMs: 0 });
  const ended = new Promise((r) => q.onStatus((up: boolean) => up || r(true)));
  say("linked", (await q.call("door", "capabilities")).length >= 0);
  await ended;
  say("ended", true);
  await sleep(3_000); // the door back, and the revoked key still out
  say("after revoke", await refused(q.call("door", "capabilities")));
  q.close();
}

await run().catch((e) => say("error", String(e?.stack ?? e)));
Deno.exit(0);
