import { useState } from "react";
import TaskShell from "./components/TaskShell.jsx";
import Closed from "./pages/Closed.jsx";
import CodeEntry from "./pages/CodeEntry.jsx";
import GradingTask from "./pages/GradingTask.jsx";
import { loadParticipantWorkspace, submitGrade } from "./lib/api.js";
import { isProjectClosed } from "./lib/taskRouting.js";

const SAVED_CODE_KEY = "trapqa.participationCode";

export default function App() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [workspace, setWorkspace] = useState(null);
  const [selectedIndex, setSelectedIndex] = useState(0);

  async function loadCode(codeInput) {
    const code = codeInput || window.sessionStorage.getItem(SAVED_CODE_KEY) || "";
    setLoading(true);
    setError("");
    try {
      const nextWorkspace = await loadParticipantWorkspace(code);
      const firstIncomplete = findFirstIncompleteIndex(nextWorkspace.tasks, nextWorkspace.submissions);
      window.sessionStorage.setItem(SAVED_CODE_KEY, nextWorkspace.codeRecord.code);
      setWorkspace(nextWorkspace);
      setSelectedIndex(firstIncomplete === -1 ? 0 : firstIncomplete);
    } catch (err) {
      setError(err.message || "Unable to load this participation code.");
      setWorkspace(null);
      window.sessionStorage.removeItem(SAVED_CODE_KEY);
    } finally {
      setLoading(false);
    }
  }

  function restart() {
    window.sessionStorage.removeItem(SAVED_CODE_KEY);
    setWorkspace(null);
    setSelectedIndex(0);
    setError("");
  }

  async function handleGrade(humanGrade) {
    const task = workspace.tasks[selectedIndex];
    const submission = await submitGrade({
      code: workspace.codeRecord.code,
      codeRecord: workspace.codeRecord,
      task,
      humanGrade,
    });
    applySubmission(task.id, submission);
  }

  function applySubmission(taskId, submission) {
    const nextSubmissions = { ...workspace.submissions, [taskId]: submission };
    setWorkspace({ ...workspace, submissions: nextSubmissions });
  }

  if (!workspace) {
    return <CodeEntry onSubmit={loadCode} loading={loading} error={error} />;
  }

  if (isProjectClosed(workspace.codeRecord)) {
    return <Closed codeRecord={workspace.codeRecord} onRestart={restart} />;
  }

  const task = workspace.tasks[selectedIndex];
  const submission = workspace.submissions[task.id];

  return (
    <TaskShell
      codeRecord={workspace.codeRecord}
      tasks={workspace.tasks}
      submissions={workspace.submissions}
      selectedIndex={selectedIndex}
      onSelect={setSelectedIndex}
      onPrevious={() => setSelectedIndex((index) => Math.max(0, index - 1))}
      onNext={() => setSelectedIndex((index) => Math.min(workspace.tasks.length - 1, index + 1))}
    >
      <GradingTask task={task} submission={submission} onSubmit={handleGrade} />
    </TaskShell>
  );
}

function findFirstIncompleteIndex(tasks, submissions) {
  return tasks.findIndex((task) => !submissions[task.id]);
}
