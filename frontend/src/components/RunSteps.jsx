import { STEPS } from "../data.js";

/** The run trace as code lines with a status pill per step. states: { step: { state, text } } */
export default function RunSteps({ states = {}, style }) {
  return (
    <div className="steps" style={style}>
      {STEPS.map(([step, variable, model]) => {
        const s = states[step] || { state: "", text: "ready" };
        return (
          <div key={step} className={"st " + s.state} data-step={step}>
            <span className="pst">{s.text}</span>
            <div className="ln">
              <span className="tk-k">{variable}</span> = <span className="tk-f">step</span>(
              <span className="tk-s">"{step}"</span>, {model})
            </div>
          </div>
        );
      })}
    </div>
  );
}
