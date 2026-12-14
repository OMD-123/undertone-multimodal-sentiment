import { pct } from "../lib.js";

export function Strip({ metrics }) {
  const st = (metrics && metrics.stats) || {};
  const nums = st.three_way && st.pos_vs_neg
    ? `${pct(st.three_way)} three-way · ${pct(st.pos_vs_neg)} positive vs negative`
    : "82.7% three-way · 89.5% positive vs negative";
  return (
    <div className="strip">
      Measured on held-out data: <b id="stripNums">{nums}</b>&nbsp; <a href="#accuracy">See the numbers →</a>
    </div>
  );
}

const STATUS = {
  loading: ["pill", "Loading models"],
  ready: ["pill ready", "Models ready"],
  fail: ["pill fail", "Model load failed"],
};

export function Nav({ health }) {
  const [cls, text] = STATUS[health] || STATUS.loading;
  return (
    <nav>
      <div className="wrap">
        <a className="brand" href="#top" aria-label="Undertone home">
          <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden="true">
            <rect x="8" y="12" width="3" height="9" rx="1.5" fill="#f6f6f6" />
            <rect x="14.5" y="7" width="3" height="14" rx="1.5" fill="#f6f6f6" />
            <rect x="21" y="14" width="3" height="7" rx="1.5" fill="#f6f6f6" />
            <rect x="7" y="24.5" width="18" height="2.4" rx="1.2" fill="#f65c4f" />
          </svg>
          Undertone
        </a>
        <div className="navlinks">
          <a href="#demo">Demo</a><a href="#workbench">Workbench</a><a href="#how">How it works</a>
          <a href="#stream">Live stream</a><a href="#accuracy">Accuracy</a><a href="#limits">Limits</a>
        </div>
        <div className={cls} id="status"><i></i><span>{text}</span></div>
        <a className="btn-white" href="#workbench">Analyse a post</a>
      </div>
    </nav>
  );
}

export function Footer() {
  return (
    <footer>
      <div className="wrap">
        <p className="bigname" aria-hidden="true">Undertone</p>
        <div className="fine">
          <span>Undertone · multimodal sentiment analysis for social media</span>
          <span>Runs locally. Uploaded files are processed in memory and deleted after each request.</span>
        </div>
      </div>
    </footer>
  );
}
