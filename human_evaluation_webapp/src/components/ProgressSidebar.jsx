import { useMemo, useState } from "react";
import { CheckCircle2, Circle, Search } from "lucide-react";

export default function ProgressSidebar({ tasks, submissions, selectedIndex, onSelect }) {
  const [questionIdFilter, setQuestionIdFilter] = useState("");
  const completed = tasks.filter((task) => submissions[task.id]).length;
  const normalizedFilter = questionIdFilter.trim().replace(/^id\s*/i, "");
  const filteredTasks = useMemo(
    () => tasks
      .map((task, index) => ({ task, index }))
      .filter(({ task }) => !normalizedFilter || String(task.questionId).includes(normalizedFilter)),
    [tasks, normalizedFilter],
  );

  return (
    <aside className="sidebar">
      <div className="sidebarHeader">
        <div>
          <p className="eyebrow">Progress</p>
          <h2>{completed} / {tasks.length}</h2>
        </div>
        <div className="progressRing" aria-label={`${completed} completed out of ${tasks.length}`}>
          {tasks.length === 0 ? 0 : Math.round((completed / tasks.length) * 100)}%
        </div>
      </div>

      <div className="searchShell">
        <Search size={14} />
        <label className="srOnly" htmlFor="question-id-filter">Jump to question ID</label>
        <input
          id="question-id-filter"
          type="search"
          inputMode="numeric"
          value={questionIdFilter}
          onChange={(event) => setQuestionIdFilter(event.target.value)}
          placeholder="Jump to question ID"
        />
      </div>

      <div className="taskList">
        {filteredTasks.map(({ task, index }) => {
          const isComplete = Boolean(submissions[task.id]);
          const isActive = index === selectedIndex;
          return (
            <button
              type="button"
              className={`taskListItem ${isActive ? "active" : ""}`}
              onClick={() => onSelect(index)}
              key={task.id}
            >
              {isComplete ? <CheckCircle2 size={16} className="doneIcon" /> : <Circle size={16} className="todoIcon" />}
              <span>
                <strong>ID {task.questionId}</strong>
              </span>
            </button>
          );
        })}
        {filteredTasks.length === 0 ? (
          <p className="taskListEmpty">No assigned task matches that question ID.</p>
        ) : null}
      </div>
    </aside>
  );
}
