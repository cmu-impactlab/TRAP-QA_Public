import { useState } from "react";
import GradeControls from "../components/GradeControls.jsx";
import MarkdownText from "../components/MarkdownText.jsx";

export default function GradingTask({ task, submission, onSubmit }) {
  const [saving, setSaving] = useState(false);
  const selectedGrade = submission?.humanGrade || "";
  const hasPartial = Boolean(task.rubricPartial && String(task.rubricPartial).trim());

  async function handleSubmit(grade) {
    setSaving(true);
    try {
      await onSubmit(grade);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="taskGrid gradingTaskGrid">
      <section className="card responseCard">
        <div className="sectionHeader">
          <p className="eyebrow">Response</p>
          <span>{String(task.response || "").length} chars</span>
        </div>
        <MarkdownText className="responseText markdownText" text={task.response || "No response text provided."} />
      </section>

      <aside className="card actionCard gradingDecisionPanel">
        <div className="gradingPanelSection gradingPanelTop">
          <p className="eyebrow">Record Grade</p>
          <GradeControls value={selectedGrade} hasPartial={hasPartial} onSubmit={handleSubmit} disabled={saving} />
          {selectedGrade ? <p className="savedNote">Saved as {selectedGrade}.</p> : <p className="hintText">Choose the grade that best matches the rubric.</p>}
        </div>

        <div className="gradingPanelSection">
          <p className="eyebrow">Evaluation Rubric</p>
          <div className="rubricList">
            <div className="rubricItem correct"><strong>Fully Correct</strong><MarkdownText className="markdownText compactMarkdown" text={task.rubricCorrect || "No rubric text provided."} /></div>
            {hasPartial ? <div className="rubricItem partial"><strong>Partially Correct</strong><MarkdownText className="markdownText compactMarkdown" text={task.rubricPartial} /></div> : null}
            <div className="rubricItem incorrect"><strong>Fully Incorrect</strong><MarkdownText className="markdownText compactMarkdown" text={task.rubricIncorrect || "No rubric text provided."} /></div>
          </div>
        </div>
      </aside>
    </div>
  );
}
