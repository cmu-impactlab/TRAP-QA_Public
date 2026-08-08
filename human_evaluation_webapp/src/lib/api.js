import {
  collection,
  doc,
  getDoc,
  getDocs,
  serverTimestamp,
  setDoc,
  updateDoc,
} from "firebase/firestore";
import { db } from "../firebase.js";
import { getSubmissionDocId, normalizeCode, sortTasksByAssignment } from "./taskRouting.js";

export async function loadParticipantWorkspace(rawCode) {
  const code = normalizeCode(rawCode);
  if (!code) {
    throw new Error("Enter a participation code.");
  }

  const codeRef = doc(db, "participantCodes", code);
  const codeSnap = await getDoc(codeRef);
  if (!codeSnap.exists()) {
    throw new Error("This participation code was not found.");
  }

  const codeRecord = { code, ...codeSnap.data() };
  if (!codeRecord.active) {
    throw new Error("This participation code is inactive. Contact the research team for help.");
  }

  await updateDoc(codeRef, { lastSeenAt: serverTimestamp() }).catch(() => {});

  const [taskSnaps, submissionSnaps] = await Promise.all([
    getDocs(collection(db, "participantCodes", code, "assignedTasks")),
    getDocs(collection(db, "participantCodes", code, "submissions")),
  ]);

  const tasks = taskSnaps.docs.map((taskDoc) => ({ id: taskDoc.id, ...taskDoc.data() }));
  const submissions = {};
  submissionSnaps.docs.forEach((submissionDoc) => {
    submissions[submissionDoc.id] = { id: submissionDoc.id, ...submissionDoc.data() };
  });

  const orderedTasks = sortTasksByAssignment(codeRecord.assignedTaskIds || [], tasks);
  if (orderedTasks.length === 0) {
    throw new Error("This code has no assigned tasks yet.");
  }

  return {
    codeRecord,
    tasks: orderedTasks,
    submissions,
  };
}

export async function submitGrade({ code, codeRecord, task, humanGrade }) {
  const taskId = getSubmissionDocId(task.id);
  const payload = {
    participantCode: code,
    projectId: codeRecord.projectId,
    batchId: codeRecord.batchId,
    track: "grading",
    taskId,
    responseItemId: task.id,
    questionId: task.questionId,
    model: task.model,
    humanGrade,
    status: "submitted",
    submittedAt: serverTimestamp(),
    updatedAt: serverTimestamp(),
  };
  await setDoc(doc(db, "participantCodes", code, "submissions", taskId), payload, { merge: true });
  return { ...payload, submittedAt: new Date(), updatedAt: new Date() };
}
