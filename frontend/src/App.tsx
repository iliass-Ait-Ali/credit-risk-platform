import { useEffect } from "react";
import { HashRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { Layout } from "./Layout";
import { Agreement } from "./pages/Agreement";
import { ApplyEntry, FinancialStep, LoanStep, PersonalStep, ReviewStep } from "./pages/Apply";
import { Applications, Dashboard } from "./pages/Dashboard";
import { Help, NotFound } from "./pages/Help";
import { Home } from "./pages/Home";
import { LoanPage } from "./pages/LoanPage";
import { PrintOffer, PrintStatement } from "./pages/Print";
import { Processing } from "./pages/Processing";
import { ResultPage } from "./pages/Result";
import { SignIn } from "./pages/SignIn";
import { RequireAuth, SessionProvider } from "./session";

/** A new page should start at the top, like a real navigation. */
function ScrollToTop() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [pathname]);
  return null;
}

const guard = (element: React.ReactElement) => <RequireAuth>{element}</RequireAuth>;

export function App() {
  return (
    <HashRouter>
      <SessionProvider>
        <ScrollToTop />
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<Home />} />
            <Route path="signin" element={<SignIn />} />
            <Route path="help" element={<Help />} />
            <Route path="apply" element={guard(<ApplyEntry />)} />
            <Route path="apply/personal" element={guard(<PersonalStep />)} />
            <Route path="apply/financial" element={guard(<FinancialStep />)} />
            <Route path="apply/loan" element={guard(<LoanStep />)} />
            <Route path="apply/review" element={guard(<ReviewStep />)} />
            <Route path="apply/processing" element={guard(<Processing />)} />
            <Route path="dashboard" element={guard(<Dashboard />)} />
            <Route path="applications" element={guard(<Applications />)} />
            <Route path="applications/:id" element={guard(<ResultPage />)} />
            <Route path="applications/:id/agreement" element={guard(<Agreement />)} />
            <Route path="applications/:id/offer" element={guard(<PrintOffer />)} />
            <Route path="loans/:id" element={guard(<LoanPage />)} />
            <Route path="loans/:id/statement" element={guard(<PrintStatement />)} />
            <Route path="home" element={<Navigate to="/" replace />} />
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </SessionProvider>
    </HashRouter>
  );
}
