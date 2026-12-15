import { Eye, EyeOff } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Navigate, useNavigate, useSearchParams } from "react-router-dom";
import { ApiError } from "../api";
import { useAuth } from "../session";
import { Alert, Button, Card, Field, Logo, Spinner } from "../ui";

export function SignIn() {
  const { user, loading, login, register } = useAuth();
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const mode = params.get("mode") === "register" ? "register" : "login";
  const next = params.get("next") ?? "/dashboard";

  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [show, setShow] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});

  if (loading) return <Spinner />;
  if (user) return <Navigate to={next.startsWith("/") ? next : "/dashboard"} replace />;

  const switchMode = (value: "login" | "register") => {
    const copy = new URLSearchParams(params);
    if (value === "register") copy.set("mode", "register");
    else copy.delete("mode");
    setParams(copy, { replace: true });
    setError(null);
    setFieldErrors({});
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setError(null);
    const local: Record<string, string> = {};
    if (mode === "register" && fullName.trim().length < 3) local.full_name = "Enter your full name.";
    if (!/^[^@\s]+@[^@\s]+\.[^@\s]{2,}$/.test(email.trim())) local.email = "Enter a valid email address.";
    if (mode === "register" && password.length < 8) local.password = "Use at least 8 characters.";
    if (mode === "login" && password === "") local.password = "Enter your password.";
    setFieldErrors(local);
    if (Object.keys(local).length) return;
    setBusy(true);
    try {
      if (mode === "register") await register(email.trim(), password, fullName.trim());
      else await login(email.trim(), password);
      navigate(next.startsWith("/") ? next : "/dashboard", { replace: true });
    } catch (caught) {
      if (caught instanceof ApiError) {
        setError(caught.message);
        setFieldErrors(caught.fields);
      } else setError("Something went wrong. Please try again.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page narrow">
      <Card className="auth-card">
        <div className="auth-head">
          <Logo />
          <h1>{mode === "login" ? "Welcome back" : "Create your account"}</h1>
          <p>
            {mode === "login"
              ? "Sign in to continue your application or see your loans."
              : "It takes a minute. You can then apply for a loan online."}
          </p>
        </div>
        {error && <Alert tone="danger">{error}</Alert>}
        <form onSubmit={submit} noValidate>
          {mode === "register" && (
            <Field label="Full name" error={fieldErrors.full_name}>
              {(props) => (
                <input {...props} autoComplete="name" value={fullName} onChange={(e) => setFullName(e.target.value)} />
              )}
            </Field>
          )}
          <Field label="Email address" error={fieldErrors.email}>
            {(props) => (
              <input
                {...props}
                type="email"
                autoComplete="email"
                inputMode="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            )}
          </Field>
          <Field
            label="Password"
            error={fieldErrors.password}
            hint={mode === "register" ? "At least 8 characters." : undefined}
          >
            {(props) => (
              <div className="input-group">
                <input
                  {...props}
                  type={show ? "text" : "password"}
                  autoComplete={mode === "login" ? "current-password" : "new-password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
                <button
                  type="button"
                  className="addon addon-btn"
                  onClick={() => setShow((value) => !value)}
                  aria-label={show ? "Hide password" : "Show password"}
                >
                  {show ? <EyeOff size={18} /> : <Eye size={18} />}
                </button>
              </div>
            )}
          </Field>
          <Button type="submit" size="lg" block disabled={busy}>
            {busy ? "Please wait..." : mode === "login" ? "Sign In" : "Create account"}
          </Button>
        </form>
        <p className="auth-switch">
          {mode === "login" ? "New to CrediFlow? " : "Already have an account? "}
          <button type="button" className="link-btn" onClick={() => switchMode(mode === "login" ? "register" : "login")}>
            {mode === "login" ? "Create an account" : "Sign in"}
          </button>
        </p>
      </Card>
    </div>
  );
}
