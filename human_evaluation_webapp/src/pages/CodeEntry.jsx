import { useState } from "react";
import { KeyRound, ShieldCheck } from "lucide-react";

export default function CodeEntry({ onSubmit, loading, error }) {
  const [code, setCode] = useState("");

  function handleSubmit(event) {
    event.preventDefault();
    onSubmit(code);
  }

  return (
    <main className="entryPage">
      <section className="entryPanel card">
        <div className="entryIcon"><ShieldCheck size={34} /></div>
        <p className="eyebrow">TRAP-QA Human Evaluation</p>
        <h1>Enter your participation code</h1>
        <p className="entryCopy">
          Your code loads only the tasks assigned to you. Contact the research team if your code does not work.
        </p>
        <form onSubmit={handleSubmit} className="codeForm">
          <label htmlFor="participation-code">Participation code</label>
          <div className="codeInputShell">
            <KeyRound size={18} />
            <input
              id="participation-code"
              value={code}
              onChange={(event) => setCode(event.target.value)}
              placeholder="TQ-XXXX-XXXX-XXXX"
              autoComplete="off"
              autoCapitalize="characters"
            />
          </div>
          {error ? <div className="errorBox">{error}</div> : null}
          <button type="submit" className="primaryButton" disabled={loading}>
            {loading ? "Loading..." : "Continue"}
          </button>
        </form>
      </section>
    </main>
  );
}