import { useCallback, useRef, useState } from "react";
import { useHealth, useMetrics } from "./hooks.js";
import { Footer, Nav } from "./components/Header.jsx";
import Hero from "./components/Hero.jsx";
import { Demo, Features, HowItWorks, Stats } from "./components/Sections.jsx";
import Workbench from "./components/Workbench.jsx";
import LiveStream from "./components/LiveStream.jsx";

export default function App() {
  const health = useHealth();
  const metrics = useMetrics();
  // what the hero code panel shows: the looping example, or your own post
  const [run, setRun] = useState({ mode: "demo" });
  const backToDemo = useCallback(() => setRun({ mode: "demo" }), []);
  const bench = useRef(null);

  return (
    <>
      <Nav health={health} />
      <Hero run={run} onIdle={backToDemo} />
      <Stats metrics={metrics} />
      <div className="wrap">
        <Demo />
        <Workbench apiRef={bench} onRun={setRun} />
      </div>
      <HowItWorks />
      <div className="wrap">
        <Features onTry={(text) => bench.current && bench.current.tryText(text)} />
        <LiveStream />
      </div>
      <Footer />
    </>
  );
}
