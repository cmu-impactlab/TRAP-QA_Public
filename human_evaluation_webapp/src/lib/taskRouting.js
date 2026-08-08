export function normalizeCode(input) {
  return String(input || "").trim().toUpperCase();
}

export function getSubmissionDocId(taskId) {
  return String(taskId || "");
}

export function sortTasksByAssignment(assignedTaskIds, tasks) {
  const byId = new Map(tasks.map((task) => [task.id, task]));
  return assignedTaskIds.map((id) => byId.get(id)).filter(Boolean);
}

export function isProjectClosed(codeRecord) {
  return codeRecord?.projectStatus === "closed" || codeRecord?.active === false;
}
