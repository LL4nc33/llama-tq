# ui

The UI of llama.cpp: the packages in `lib` and the apps built on them.

```text
ui/
├── lib/
│   ├── ui/           @ggml-org/llama-ui: design tokens, fonts, surfaces and components
│   ├── voice/        @ggml-org/llama-voice: microphone capture, transcription and dictation
│   ├── harness/      @ggml-org/llama-harness: the agentic loop, headless
│   ├── demo/         @ggml-org/llama-demo: scripted demo videos for PRs and docs
│   └── huggingface/  @ggml-org/llama-huggingface: a Hugging Face account, and sharing to it
└── apps/
    └── chat/       Llama Chat, the chat app that llama-server serves
```

- [`lib/ui`](lib/ui/README.md) draws the parts and handles interaction, with no business logic. It is built with
  `@sveltejs/package` and published to npm as `@ggml-org/llama-ui` by upstream llama.cpp (llama-tq publishes no npm packages). Apps in this repo skip the package: they compile
  its sources as part of their own build, so they hold no copy of a component, a token or a font.
- [`lib/voice`](lib/voice/README.md) records the microphone and turns speech into text through llama-server, with no
  UI: Llama UI draws the voice parts. It is plain TypeScript built with `tsc`, plus a Svelte entry
  (`@ggml-org/llama-voice/svelte`). Apps in this repo compile its sources too. It is not published to npm yet.
- [`lib/harness`](lib/harness/README.md) is the agentic loop: plain TypeScript with no UI and no dependencies. An app
  gives it an inference client and tools, and reads its events.
- [`lib/demo`](lib/demo/README.md) records scripted demo videos of the apps for PRs and docs, and renders them on the
  Llama brand. It is Node TypeScript that an app adds as a local `file:` dependency and imports by name, with the app's own
  Playwright; it is private, not published to npm.
- [`lib/huggingface`](lib/huggingface/README.md) gives an app a Hugging Face account: signing in from the browser,
  and sharing a conversation to a dataset as an agent trace, with the components for both. It knows no app; apps in
  this repo compile its sources too. It is not published yet.
- [`apps/chat`](apps/chat/README.md) talks to llama-server, stores conversations and runs the agentic loop through the
  harness. CMake builds it into llama-server (see `scripts/ui-assets.cmake`); upstream llama.cpp publishes it to npm as
  `@ggml-org/llama-chat` (with `llama-chat` as its short name), so `npx llama-chat` runs upstream's build against any
  llama-server.

Each folder is its own npm package with its own `package-lock.json`: run `npm ci` in the one you work on. Building,
checking and testing `apps/chat` needs no install in `lib/ui`, `lib/voice`, `lib/harness` or `lib/demo`.

The split between library and app is not finished. Llama Chat takes its tokens, fonts, surfaces and base components
from `lib/ui`, but still has its own versions of what the library holds above those (ActionIcon, SearchInput, Logo,
SyntaxHighlightedCode and the Model UI), and `DESIGN.md` and the full Storybook still sit beside the app.

## Releases

Upstream llama.cpp versions the npm packages `@ggml-org/llama-ui` and `@ggml-org/llama-chat` by hand and publishes them
from its own workflows; llama-tq has no npm publish workflow (`.github/workflows` holds `ui.yml` and `ui-build.yml`).
In llama-tq, Llama Chat is built by `ui-build.yml` and embedded into the llama-server of every release archive.
