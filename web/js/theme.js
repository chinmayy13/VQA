// Runs before the page is drawn, so that it never flashes in the wrong theme.
(() => {
  const root = document.documentElement;
  const system = matchMedia("(prefers-color-scheme: dark)");
  const saved = () => {
    try {
      return localStorage.getItem("theme");
    } catch {
      return null;
    }
  };
  const follow = () => (root.dataset.theme = saved() ?? (system.matches ? "dark" : "light"));
  follow();
  system.addEventListener("change", follow);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  root.classList.add("anim");
  // Headlines wait for the main script. If it never starts, show them anyway.
  setTimeout(() => root.dataset.started ?? root.classList.remove("anim"), 4000);
})();
