import { LockKeyhole } from "lucide-react";

export default function Closed({ codeRecord, onRestart }) {
  return (
    <main className="entryPage">
      <section className="entryPanel card">
        <div className="entryIcon"><LockKeyhole size={34} /></div>
        <p className="eyebrow">Closed</p>
        <h1>This evaluation is no longer accepting submissions</h1>
        <p className="entryCopy">
          The project or participation code is closed. Contact the research team if you believe this is a mistake.
        </p>
        <button type="button" className="secondaryButton" onClick={onRestart}>Enter another code</button>
        {codeRecord?.label ? <p className="codeFootnote">Code label: {codeRecord.label}</p> : null}
      </section>
    </main>
  );
}