import { Mail } from "lucide-react";
import { Link } from "react-router-dom";
import { useConfig } from "../session";
import { Button, Card, PageTitle } from "../ui";

export function Help() {
  const config = useConfig();
  const faqs: [string, React.ReactNode][] = [
    [
      "Is this a real loan?",
      <>No. CrediFlow is a demonstration built on a public dataset. Applications are scored, offers can be "signed" and instalments "paid", but no credit bureau is consulted, no identity is verified and no money is lent or moved.</>,
    ],
    [
      "How is my application decided?",
      <>In two stages. First, written rules check eligibility and affordability: your monthly instalment may not exceed {Math.round(config.max_payment_to_income * 100)}% of your assessed income. If you pass, a statistical risk model prices the offer. The model never declines an application by itself: the riskiest few percent are sent to a person.</>,
    ],
    [
      "Which of my details influence the decision?",
      <>Income, the loan amount and term, employment status and length of employment. Your age only limits how long a term can run. Marital status and number of dependents are collected for your records but are not used in any decision.</>,
    ],
    [
      "How accurate is the risk model?",
      <>Modestly. It uses only what this form collects and ranks risk with an ROC-AUC of about 0.60 on held-out data, far below a model with credit-bureau history. That is exactly why affordability is decided by explicit rules and why the model can only price or refer.</>,
    ],
    [
      "What happens to my data?",
      <>Your account, application answers and loan are stored in this demo's database. Your national ID is never stored: only its last three characters are kept as a reference. Please use fictional details.</>,
    ],
    [
      "Why was my application declined?",
      <>The decision page lists the specific rule behind it and what you can change, such as a lower amount or a longer term. You can retry straight from that page.</>,
    ],
    [
      "How long is an offer valid?",
      <>{config.offer_valid_days} days from the decision. After that it expires and you can start a new application.</>,
    ],
  ];
  return (
    <div className="page narrow">
      <Card>
        <PageTitle sub="Straight answers about how CrediFlow works.">Help</PageTitle>
        <div className="faq">
          {faqs.map(([question, answer]) => (
            <details key={question}>
              <summary>{question}</summary>
              <p>{answer}</p>
            </details>
          ))}
        </div>
        <div className="help-contact">
          <Mail size={22} />
          <div>
            <strong>Still need help?</strong>
            <p>
              Write to <a href={`mailto:${config.support_email}`}>{config.support_email}</a>.
            </p>
          </div>
          <Button to="/apply" variant="secondary">
            Start an application
          </Button>
        </div>
      </Card>
    </div>
  );
}

export function NotFound() {
  return (
    <div className="page narrow center-text">
      <PageTitle sub="The page you are looking for does not exist.">Page not found</PageTitle>
      <Link className="btn btn-primary btn-md" to="/">
        <span>Go home</span>
      </Link>
    </div>
  );
}
