# Security and resource ownership

## What stays local

Agent On-Demand sends inference to the engine it started over an owned private Unix socket. It does not reuse an existing endpoint or retry a request on a hosted provider. It checks the active turn and the [offline routing settings](../README.md#run-an-offline-omp-session) before starting an engine or sending inference. Native hosted-parent → local-worker delegation is blocked because OMP can send the task label, including the assignment, through the parent's provider before the worker runs. See the [routing analysis](mixed-provider.md).

**Local inference is not local-only processing.** OMP supplies the active conversation and tool definitions, and it executes tools. The plugin does not filter the conversation to an assignment or sandbox files, commands, tools, extensions, or network access. An offline OMP profile limits model routing, not everything the session can do. Disable tools and other extensions you do not trust. Session transcripts and logs may persist locally. If you send a finding back to a hosted session, that session can send it to its provider. For sensitive work, keep the result and diagnostics in an access-controlled local file.

## What you must trust

Use a trusted OMP release, plugin revision, engine executable and libraries, model files, templates and any optional drafts or profiles. The checks identify the configured engine, placement and input artifacts to the degree described in each [engine guide](omp-compatibility.md#engine-matrix); they are not a sandbox or general authentication of the host, weights or software. Keep these files immutable during a turn. An absolute `engine` adapter module runs **inside OMP with its OS permissions**. It can read files, access the network and start processes. A custom adapter is not qualified by the plugin's version check. Treat preset files, launch arguments and environment overrides as trusted configuration, not as untrusted project input.

The private socket is not a boundary against other programs running as your user, or an administrator. The separate loopback port is also local, not private. llama.cpp and tqLLM expose native TCP APIs alongside their web UI or monitor. Maya and Strata expose read-only status. Do not forward these ports or use them as multi-user inference services. Do not make independent requests over the public listener while relying on single-turn behavior.

## Ownership and contention

On Linux, a short-lived lease owns one process tree and one private workspace. Kernel closure of OMP's lease channel triggers cleanup even after `SIGKILL`. The lease signals its private process group, escalates after 0.8 seconds, and reaps its own children, including adopted descendants. It does not search for or terminate processes by executable name, port or stale PID file. It removes the workspace before confirming cleanup. The reaping deadline is 2.8 seconds, or 10 seconds total for built-in Strata. A shorter stop returns early. A timeout is an unverified cleanup, not a success. The affected OMP process blocks further use of that port. A missing receipt after OMP dies proves nothing. The guarantee does not cover a separately killed lease, an unkillable kernel task, or resources outside the owned tree. See [Linux prerequisites and platform limits](omp-compatibility.md#linux-lifecycle-prerequisites).

A FIFO queue coordinates presets using the same port **inside one OMP process**, including while the active turn waits for a tool or the engine is stopping. A cancelled queued request does not interrupt the active engine. Independent OMP processes do not share this queue. An occupied port is refused, never adopted. Different ports do not reserve a GPU or guarantee available RAM, VRAM, or bandwidth. Size and schedule overlapping runs yourself. A free TCP port or low VRAM usage is not proof of process cleanup.

Set `AGENT_ONDEMAND_DIAGNOSTICS=1` for JSON lifecycle records on stderr. An `owned-tree` receipt reports the lease outcome; `failed` means cleanup could not be verified. The records do not include prompts, generated text or credentials. Engine errors can include excerpts from native logs; review stderr before sharing it.

## Reporting a security issue

Use the maintainer's private contact channel if one is available. Do not post credentials, private files, prompts or full engine logs to a public issue. Include the plugin revision, OMP version, engine build, platform and a description with sensitive details removed.
