# TRAP-QA Human Evaluation Webapp

Participant-facing webapp for TRAP-QA human grading. Participants enter a private code, review their assigned question/response pairs, and submit Correct, Partial, or Incorrect labels to Firestore. The browser app never reads local files or evaluator grades.

## Local Setup

```bash
cd human_evaluation_webapp
npm install
cp .env.example .env.local
```

Fill `.env.local` with the Firebase web app config from the Firebase console.

## Development

```bash
npm run dev
```

Open the printed local URL in Chrome or Edge.

## Build

```bash
npm run build
```

## Deploy

```bash
firebase deploy --project trap-qa-human-evaluations-2 --only hosting,firestore:rules
```

Run deploy from this `human_evaluation_webapp/` folder only after testing the production build. The Firebase CLI must be logged into an account authorised for `trap-qa-human-evaluations-2`.

## Data Flow

```text
evaluated response source + TRAP-QA dataset
-> src/firebase_eval/create_human_evaluation_run.py
-> Firestore
-> this deployed webapp reads assigned grading tasks and writes submissions
-> immutable analysis snapshot
-> src/firebase_eval/export_human_evaluation_results.py
-> data/human_evaluation/result.json
```

The webapp reads only participant-code task snapshots under `participantCodes/{code}/assignedTasks`. Candidate-model names, evaluator labels, sampling metadata, and analysis data are not displayed to graders.
## Security Notes

Do not commit Firebase Admin SDK service-account JSON files. Keep them outside this folder or under an ignored `secrets/` directory. The webapp uses only public Firebase web config; privileged import/export operations happen through local Python scripts using Admin SDK credentials.
