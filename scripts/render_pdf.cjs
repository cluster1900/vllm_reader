#!/usr/bin/env node
// Render a print-ready HTML file into an A4 PDF with outline bookmarks using Chrome via puppeteer-core.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

function loadPuppeteer() {
  try {
    return require('puppeteer-core');
  } catch {
    const pnpmDir = path.resolve(__dirname, '..', 'node_modules', '.pnpm');
    if (fs.existsSync(pnpmDir)) {
      const entry = fs.readdirSync(pnpmDir).find((name) => name.startsWith('puppeteer-core@'));
      if (entry) {
        return require(path.join(pnpmDir, entry, 'node_modules', 'puppeteer-core'));
      }
    }
    throw new Error('puppeteer-core not found; run "pnpm install --frozen-lockfile" first');
  }
}

function findChrome(explicitConfig) {
  if (explicitConfig && fs.existsSync(explicitConfig)) {
    try {
      const cfg = JSON.parse(fs.readFileSync(explicitConfig, 'utf8'));
      if (cfg.executablePath && fs.existsSync(cfg.executablePath)) {
        return {executablePath: cfg.executablePath, args: cfg.args || ['--no-sandbox', '--disable-dev-shm-usage']};
      }
    } catch {
      // fall through to auto-detection
    }
  }
  const candidates = [
    process.env.CHROME_PATH,
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ].filter(Boolean);
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return {executablePath: candidate, args: ['--no-sandbox', '--disable-dev-shm-usage']};
    }
  }
  throw new Error('Could not find Google Chrome or Chromium; set CHROME_PATH or pass a puppeteer config.');
}

async function main() {
  const [, , inputHtml, outputPdf, puppeteerConfigPath] = process.argv;
  if (!inputHtml || !outputPdf) {
    throw new Error('usage: render_pdf.cjs INPUT.html OUTPUT.pdf [PUPPETEER_CONFIG.json]');
  }
  const puppeteer = loadPuppeteer();
  const launchOpts = findChrome(puppeteerConfigPath);
  const browser = await puppeteer.launch({
    executablePath: launchOpts.executablePath,
    args: [...new Set([...launchOpts.args, '--font-render-hinting=none'])],
    headless: true,
    protocolTimeout: 600000,
  });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(300000);
    await page.setViewport({width: 1200, height: 1697, deviceScaleFactor: 1});
    const fileUrl = pathToFileURL(path.resolve(inputHtml)).href;
    await page.goto(fileUrl, {waitUntil: 'networkidle0', timeout: 300000});
    await page.evaluate(async () => {
      await document.fonts.ready;
      const imgs = Array.from(document.images);
      await Promise.all(
        imgs.map((img) =>
          img.complete
            ? Promise.resolve()
            : new Promise((resolve) => {
                img.addEventListener('load', resolve, {once: true});
                img.addEventListener('error', resolve, {once: true});
              })
        )
      );
    });
    fs.mkdirSync(path.dirname(path.resolve(outputPdf)), {recursive: true});
    await page.pdf({
      path: path.resolve(outputPdf),
      format: 'A4',
      printBackground: true,
      preferCSSPageSize: true,
      outline: true,
      tagged: true,
      timeout: 600000,
    });
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  process.stderr.write(`${err.stack || err.message}\n`);
  process.exitCode = 1;
});
