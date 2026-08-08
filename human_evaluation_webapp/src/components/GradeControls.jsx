const GRADES = [
  { value: "correct", label: "Correct", tone: "correct" },
  { value: "partial", label: "Partial", tone: "partial" },
  { value: "incorrect", label: "Incorrect", tone: "incorrect" },
];

export default function GradeControls({ value, hasPartial, onSubmit, disabled }) {
  return (
    <div className="controlStack">
      {GRADES.filter((grade) => hasPartial || grade.value !== "partial").map((grade) => (
        <button
          type="button"
          className={`gradeButton ${grade.tone} ${value === grade.value ? "selected" : ""}`}
          disabled={disabled}
          onClick={() => onSubmit(grade.value)}
          key={grade.value}
        >
          <span className="dot" />
          {grade.label}
        </button>
      ))}
    </div>
  );
}