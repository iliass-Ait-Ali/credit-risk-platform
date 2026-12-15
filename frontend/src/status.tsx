import { CircleCheck, CircleX, Clock, Hourglass } from "lucide-react";
import type { ApplicationStatus, Installment, Loan } from "./api";
import { Chip } from "./ui";

export function ApplicationChip({ status }: { status: ApplicationStatus }) {
  switch (status) {
    case "approved":
      return <Chip tone="success" icon={<CircleCheck size={18} />}>Approved</Chip>;
    case "accepted":
      return <Chip tone="success" icon={<CircleCheck size={18} />}>Disbursed</Chip>;
    case "declined":
      return <Chip tone="danger" icon={<CircleX size={18} />}>Rejected</Chip>;
    case "expired":
      return <Chip tone="danger" icon={<Clock size={18} />}>Expired</Chip>;
    case "in_review":
      return <Chip tone="warning" icon={<Hourglass size={18} />}>In review</Chip>;
  }
}

export function LoanChip({ status }: { status: Loan["status"] }) {
  return status === "active" ? (
    <Chip tone="success" icon={<CircleCheck size={18} />}>Disbursed</Chip>
  ) : (
    <Chip tone="neutral" icon={<CircleCheck size={18} />}>Repaid</Chip>
  );
}

export function InstallmentChip({ status }: { status: Installment["status"] }) {
  if (status === "paid") return <Chip tone="success" icon={<CircleCheck size={16} />}>Paid</Chip>;
  if (status === "overdue") return <Chip tone="danger" icon={<Clock size={16} />}>Overdue</Chip>;
  return <Chip tone="info" icon={<Clock size={16} />}>Upcoming</Chip>;
}
