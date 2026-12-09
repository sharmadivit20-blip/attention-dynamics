const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const {resolve} = require("node:path");
const {chromium} = require("playwright");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE || undefined,
    args: ["--no-sandbox", "--disable-dev-shm-usage"]
  });
  try {
    const errors = [];
    const page = await browser.newPage({viewport: {width: 1360, height: 900}});
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(pathToFileURL(resolve(__dirname, "../index.html")).href);
    assert.match(await page.title(), /Attention Dynamics/);
    assert.equal(await page.locator("#rows tr").count(), 7);
    assert.equal(await page.locator("#chart circle").count(), 7);
    assert.match(await page.locator("#summary").innerText(), /3 of 6/);
    await page.selectOption("#margin", "0.1");
    assert.match(await page.locator("#summary").innerText(), /4 of 6/);
    await page.selectOption("#horizon", "20");
    assert.match(await page.locator("#design").innerText(), /paired simulated markets/);
    await page.selectOption("#scenario", "joint stress");
    assert.match(await page.locator("#design").innerText(), /social proof/);
    await page.selectOption("#margin", "0");
    const passed = await page.locator("#rows td.yes").count();
    assert.equal(passed, 0);
    const empirical = page.getByRole("button", {name:"MovieLens backtest"});
    await empirical.focus();
    await page.keyboard.press("Enter");
    assert.equal(await empirical.getAttribute("aria-pressed"), "true");
    assert.equal(await page.locator("#sim-controls").isVisible(), false);
    assert.equal(await page.locator("#rows tr").count(), 8);
    assert.match(await page.locator("#design").innerText(), /84 eligible users/);
    await page.selectOption("#window", "4");
    assert.match(await page.locator("#design").innerText(), /73 eligible users/);
    await page.setViewportSize({width: 390, height: 844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
    assert.equal(await page.locator("#chart").isVisible(), true);
    assert.equal(await page.locator(".table-wrap").evaluate(el => el.scrollWidth > el.clientWidth), true);
    await page.getByRole("button", {name:"Creator simulation"}).click();
    assert.equal(await page.locator("#scenario").inputValue(), "joint stress");
    assert.deepEqual(errors, []);
    if (process.env.SCREENSHOT_PATH) await page.screenshot({path:process.env.SCREENSHOT_PATH, fullPage:true});
    console.log(`Passed Chromium ${browser.version()} on desktop and 390px mobile`);
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
