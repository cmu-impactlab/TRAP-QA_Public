import { ArrowLeft, ArrowRight, ClipboardCheck } from "lucide-react";
import ProgressSidebar from "./ProgressSidebar.jsx";

export default function TaskShell({ codeRecord, tasks, submissions, selectedIndex, onSelect, onPrevious, onNext, children }) {
  const task = tasks[selectedIndex];
  const completed = tasks.filter((item) => submissions[item.id]).length;

  return (
    <div className="appFrame">
      <header className="topbar">
        <div className="brandBlock">
          <div className="brandIcon"><ClipboardCheck size={20} /></div>
          <div>
            <h1>TRAP-QA Human Evaluation</h1>
            <p>Grading workstation</p>
          </div>
        </div>
        <div className="topbarMeta">
          <span className="pill">{codeRecord.label || codeRecord.code}</span>
          <span className="pill muted">{completed} / {tasks.length} submitted</span>
        </div>
      </header>

      <div className="workspace">
        <ProgressSidebar tasks={tasks} submissions={submissions} selectedIndex={selectedIndex} onSelect={onSelect} />
        <main className="taskPanel">
          <div className="taskHeader card">
            <div>
              <div className="taskMetaRow">
                <span className="idBadge">ID: {task?.questionId}</span>
              </div>
              <h2>{task?.question}</h2>
            </div>
            <div className="navButtons">
              <button type="button" className="iconButton" onClick={onPrevious} disabled={selectedIndex === 0} title="Previous task">
                <ArrowLeft size={18} />
              </button>
              <button type="button" className="iconButton" onClick={onNext} disabled={selectedIndex >= tasks.length - 1} title="Next task">
                <ArrowRight size={18} />
              </button>
            </div>
          </div>
          {children}
        </main>
      </div>
    </div>
  );
}
