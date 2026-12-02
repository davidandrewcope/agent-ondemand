# First tagged release: v0.1.0

Recommend **v0.1.0**, matching `package.json`. This is the first public tag, with a narrow compatibility contract. The OMP package name stays `agent-ondemand`. Keep `private: true`: OMP installs this package from GitHub, not npm. No bundled build, engine binary, model file, or plugin marketplace submission is required.

## Before tagging

1. Review the exact release commit against the [compatibility matrix](omp-compatibility.md#engine-matrix) and [trust boundary](security.md). Keep the unsupported-engine refusals. Include the [MIT license and third-party notices](../THIRD_PARTY_NOTICES.md), the patched tqLLM source diff, license and NOTICE. Do not include local profiles, credentials, diagnostic logs or model files.
2. Run `bun test`, `bun run build`, and the Linux `bun run test:lifecycle` fixture matrix on the two supported OMP versions. Require green CI on the release commit. GPU qualification is separate. Re-run the affected [hardware checks](omp-compatibility.md#qualifying-another-release) only if the engine, adapter, model configuration or compatible host contract changed since its recorded qualification.
3. Once the candidate commit is reachable on GitHub, run the installation smoke with each supported OMP executable on `PATH`. Pass the full candidate commit SHA as `AGENT_ONDEMAND_INSTALL_REF`. The smoke uses GitHub, Git, Bash and `jq`, and creates disposable profiles. Its old GitHub revision is replaced by the candidate, it checks catalog discovery without an engine, runs same-ref `plugin upgrade`, and confirms removal without deleting the preset. It does not need a GPU or make inference requests.
4. Confirm the installed package reports `0.1.0` and the lockfile resolves the candidate revision. If either check fails, do not tag. After these checks pass, the maintainer can create and push `v0.1.0` at that exact commit. Do not move an existing tag.
5. Once the tag exists, repeat `AGENT_ONDEMAND_INSTALL_REF=v0.1.0 bun run test:install` on both OMP releases before publishing the GitHub release and its notes. If tagged installation fails, do not publish. Fix it under a new version rather than reusing the tag.

The source install command **after the tag exists** is:

```sh
omp plugin install 'github:davidandrewcope/agent-ondemand#v0.1.0'
```

Install in the intended OMP profile. To switch from `main`, a local link, or an older Git pin, reinstall from the new ref. `omp plugin upgrade agent-ondemand` re-resolves the installed Git ref; it does not advance a pin to a new tag. Restart OMP after installing, upgrading, or uninstalling.

## Draft release notes

Agent On-Demand starts local inference engines as needed and presents qualified presets as `ondemand/<preset>` in Oh My Pi. Discovery does not load model weights or start a server. The active turn uses the verified process's private Unix socket for inference, including text and native OMP tool use.

- Qualified on Linux x86-64 with OMP **19.4.0** and **19.4.1**. Reference presets cover llama.cpp Qwen3.8-27B, patched tqLLM dense Qwen3.8-27B, Maya Inkling-2-Mini and the pinned Strata Swift IQ3_S hybrid bundle.
- Linux owns and reaps the engine tree on turn completion, cancellation, or loss of the OMP parent. Presets on one port take turns within an OMP process. Strata permits intentional CPU expert computation alongside verified CUDA work and has a ten-second total reaping deadline. Other engines retain their existing deadline.
- Use an offline `ondemand` parent for native local delegation. Hosted-parent → local-worker delegation is blocked. OMP tools and extensions are not sandboxed by this plugin, and returning local results to a hosted session can expose them to that provider.
- Stock tqLLM, tqLLM Flash-Next, unsupported OMP releases and non-Linux platforms are not qualified. GPU capacity, host memory, engine acquisition and models remain the operator's responsibility.

See [installation and examples](../README.md), [compatibility](omp-compatibility.md) and [security](security.md).
