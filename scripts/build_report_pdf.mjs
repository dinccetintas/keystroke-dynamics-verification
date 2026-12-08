// Build docs/report/report.pdf from docs/report/report.md (A4, print CSS in docs/report/build/style.css).
// Needs Node with the `marked` and `playwright` packages resolvable (e.g. NODE_PATH) and a Chromium.
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { marked } = require("marked");
const { chromium } = require("playwright");

const dir = path.resolve("docs/report");
const md = fs.readFileSync(path.join(dir, "report.md"), "utf8");
const css = fs.readFileSync(path.join(dir, "build", "style.css"), "utf8");
const html = `<!doctype html><html><head><meta charset="utf-8"><base href="file://${dir}/">
<style>${css}</style></head><body>${marked.parse(md)}</body></html>`;
const htmlPath = path.join(dir, "build", "report.html");
fs.writeFileSync(htmlPath, html);
const browser = await chromium.launch();
const page = await browser.newPage();
await page.goto("file://" + htmlPath);
await page.pdf({ path: path.join(dir, "report.pdf"), format: "A4", preferCSSPageSize: true, printBackground: true });
await browser.close();
console.log("wrote docs/report/report.pdf");
