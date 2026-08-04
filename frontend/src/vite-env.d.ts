/// <reference types="vite/client" />

// Declares Vite's `import.meta.env` (DEV, PROD, MODE, …) to TypeScript.
// Needed because src/lib/apiLog.ts gates dev-only console logging on
// `import.meta.env.DEV`, which Vite replaces with a literal at build time so the
// logging is removed from production bundles.
