import { expect, test } from "bun:test";
import { loadAdapter, parseConfig } from "../src/config.js";

const yaml = `presets:
  local:
    executable: /bin/llama-server
    model: /models/qwen.gguf
    maxTokens: 1024
    args:
      - --jinja
      - [--ctx-size, "4096"]
      - [--chat-template-file, "/my templates/template.jinja"]
`;

test("a preset needs no GPU setting and has one source for model limits", async () => {
  const preset = parseConfig(yaml).get("local");
  expect(preset.port).toBe(8080);
  const adapter = await loadAdapter(preset.engine);
  expect(preset.maxTokens).toBe(1024);
  expect(preset.args).toEqual(["--jinja", "--ctx-size", "4096", "--chat-template-file", "/my templates/template.jinja"]);
  expect(adapter.describe(preset).contextWindow).toBe(4096);
});

test("refuses obsolete settings rather than silently discarding engine tuning", () => {
  expect(() => parseConfig(`enableTool: true\n${yaml}`)).toThrow("enableTool");
  expect(() => parseConfig(yaml + "    options: {contextSize: 4096}\n")).toThrow("replace options");
});

test.each(["--temp 1", "[--top-k, 20]", "[true]", "[null]", "[[]]", "[[[--jinja]]]"])(
  "rejects non-argv input: %s", value => {
    expect(() => parseConfig(yaml.split("    args:")[0] + `    args: ${value}\n`)).toThrow("local.args");
  },
);
