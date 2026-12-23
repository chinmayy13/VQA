// Opens the site that runs without a server, asks about the coffee photo, and fails if the
// answer is not "coffee". Needs Playwright: node tools/check_site.cjs http://localhost:8000/
const path = require("node:path");
const { chromium } = require("playwright");

const [address, screenshot] = process.argv.slice(2);
const PHOTO = path.join(__dirname, "..", "sample_images", "coffee.png");
const PATIENCE = 240_000; // the model has to be downloaded first

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1360, height: 820 } });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("response", (reply) => reply.status() >= 400 && errors.push(`${reply.status()} ${reply.url()}`));
  const start = Date.now();
  const seconds = () => ((Date.now() - start) / 1000).toFixed(1);
  await page.goto(address);
  await page.waitForTimeout(2500); // without a graphics card, the page reloads itself once
  console.log(`${seconds()} s: open, threads ${await page.evaluate(() => crossOriginIsolated)}`);
  await page.setInputFiles("#file", PHOTO);
  await page.locator("#question").waitFor({ state: "visible" });
  await page.fill("#question", "What is in the cup?");
  await page.press("#question", "Enter");
  const answer = page.locator("#thread .answer").first();
  await answer.waitFor({ timeout: PATIENCE });
  console.log(`${seconds()} s: answered "${await answer.textContent()}"`);
  await page.locator("#thread .verdict").first().waitFor({ timeout: PATIENCE });
  console.log(`${seconds()} s: checked, "${await page.locator("#thread .verdict").first().textContent()}"`);
  if (screenshot) await page.screenshot({ path: screenshot });
  const right = (await answer.textContent()) === "coffee";
  await browser.close();
  if (errors.length || !right) {
    console.error("Failed.", errors);
    process.exit(1);
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
