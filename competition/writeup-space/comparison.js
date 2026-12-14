const lab = document.querySelector(".preview-lab");
const cases = JSON.parse(lab.querySelector("#regression-cases").textContent);
const modelButtons = [...lab.querySelectorAll("[data-model]")];
const caseButtons = [...lab.querySelectorAll("[data-case]")];
const count = lab.querySelector("#lab-count");
const percent = lab.querySelector("#lab-percent");
const info = lab.querySelector(".lab-details");
const caseTitle = lab.querySelector("#case-title");
const caseResult = lab.querySelector("#case-result");
const caseCode = lab.querySelector("#case-code code");
const caseOutput = lab.querySelector("#case-output");
const motion = matchMedia("(prefers-reduced-motion: no-preference)");
let model = "adapter";
let selected = 0;

function refreshCase() {
  const row = cases[selected];
  caseTitle.textContent = row.name;
  caseResult.textContent = row[model] ? "· Exact match" : "· No exact match";
  caseCode.textContent = row.code;
  caseOutput.textContent = row.answer;
}

function animateUpdate(element, delay = 0) {
  if (!motion.matches) return;
  element.getAnimations().forEach(animation => animation.cancel());
  element.animate(
    [{ transform: "translateY(3px)", opacity: 0.64 }, { transform: "translateY(0)", opacity: 1 }],
    { duration: 230, delay, easing: "ease-out", fill: "backwards" }
  );
}

for (const button of modelButtons) {
  button.addEventListener("click", () => {
    const next = button.dataset.model;
    if (next === model) return;
    model = next;
    for (const toggle of modelButtons) toggle.setAttribute("aria-pressed", toggle === button);
    const matches = cases.filter(row => row[model]).length;
    count.textContent = matches + "/" + cases.length;
    percent.textContent = (100 * matches / cases.length) + "%";
    animateUpdate(count);
    caseButtons.forEach((tile, index) => {
      const exact = cases[index][model];
      const verdict = exact ? "exact" : "miss";
      const changed = tile.dataset.verdict !== verdict;
      tile.dataset.verdict = verdict;
      tile.setAttribute("aria-label", "Case " + (index + 1) + ", " + cases[index].name +
        (exact ? ", exact match" : ", no exact match"));
      const symbol = tile.querySelector(".case-symbol");
      symbol.textContent = exact ? "✓" : "×";
      if (changed) animateUpdate(symbol, Math.min(index * 17, 100));
    });
    refreshCase();
  });
}

for (const button of caseButtons) {
  button.addEventListener("click", () => {
    selected = Number(button.dataset.case);
    for (const tile of caseButtons) tile.setAttribute("aria-pressed", tile === button);
    refreshCase();
    info.open = true;
  });
}

const sections = [...document.querySelectorAll(".page-nav div a")];
const targets = sections.map(link => document.querySelector(link.hash)).filter(Boolean);
function updateSection() {
  let nearest = null;
  for (const target of targets) {
    const position = target.getBoundingClientRect().top;
    if (position > 96) continue;
    if (!nearest || position > nearest.getBoundingClientRect().top) nearest = target;
  }
  for (const link of sections) {
    if (nearest && link.hash.slice(1) === nearest.id) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
let navFrame = null;
window.addEventListener("scroll", () => {
  if (navFrame !== null) return;
  navFrame = requestAnimationFrame(() => {
    updateSection();
    navFrame = null;
  });
}, { passive: true });
window.addEventListener("resize", updateSection);
updateSection();
