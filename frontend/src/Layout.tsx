import { Bell, ChevronDown, LogOut, Menu, TriangleAlert, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { api, type Notification } from "./api";
import { initials } from "./money";
import { useAuth, useConfig } from "./session";
import { Button, Logo } from "./ui";

const SEEN_KEY = "crediflow.notifications.seen";

function useClickAway(open: boolean, close: () => void) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDown = (event: MouseEvent) => {
      if (ref.current && !ref.current.contains(event.target as Node)) close();
    };
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && close();
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, close]);
  return ref;
}

function readSeen(): number {
  try {
    return Number(localStorage.getItem(SEEN_KEY) ?? 0);
  } catch {
    return 0;
  }
}

function NotificationBell() {
  const [items, setItems] = useState<Notification[]>([]);
  const [open, setOpen] = useState(false);
  const [seen, setSeen] = useState(readSeen);
  const location = useLocation();
  const navigate = useNavigate();
  const ref = useClickAway(open, () => setOpen(false));

  useEffect(() => {
    api.notifications().then(setItems).catch(() => setItems([]));
  }, [location.pathname]);

  const unread = items.some((item) => new Date(item.at).getTime() > seen);
  const toggle = () => {
    setOpen((value) => !value);
    if (!open) {
      const stamp = Date.now();
      setSeen(stamp);
      try {
        localStorage.setItem(SEEN_KEY, String(stamp));
      } catch {
        /* not persisted: the dot just reappears next visit */
      }
    }
  };

  return (
    <div className="menu-wrap" ref={ref}>
      <button
        type="button"
        className="icon-btn bell"
        onClick={toggle}
        aria-label={unread ? "Notifications, new" : "Notifications"}
        aria-expanded={open}
        aria-haspopup="true"
      >
        <Bell size={22} />
        {unread && <span className="bell-dot" aria-hidden="true" />}
      </button>
      {open && (
        <div className="dropdown notif-menu" role="menu">
          <h2>Notifications</h2>
          {items.length === 0 ? (
            <p className="muted">You're all caught up.</p>
          ) : (
            <ul>
              {items.map((item) => (
                <li key={item.id}>
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      setOpen(false);
                      navigate(item.link);
                    }}
                  >
                    <strong>{item.title}</strong>
                    <span>{item.body}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}

function UserMenu() {
  const { user, logout } = useAuth();
  const [open, setOpen] = useState(false);
  const navigate = useNavigate();
  const ref = useClickAway(open, () => setOpen(false));
  if (!user) return null;
  return (
    <div className="menu-wrap" ref={ref}>
      <button
        type="button"
        className="user-btn"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        aria-haspopup="true"
      >
        <span className="avatar" aria-hidden="true">
          {initials(user.full_name)}
        </span>
        <span className="user-name">{user.full_name}</span>
        <ChevronDown size={16} />
      </button>
      {open && (
        <div className="dropdown user-menu" role="menu">
          <p className="muted">{user.email}</p>
          <button
            type="button"
            role="menuitem"
            onClick={async () => {
              setOpen(false);
              await logout();
              navigate("/");
            }}
          >
            <LogOut size={18} /> Sign out
          </button>
        </div>
      )}
    </div>
  );
}

function TopNav() {
  const { user } = useAuth();
  const [open, setOpen] = useState(false);
  const location = useLocation();
  useEffect(() => {
    setOpen(false);
  }, [location.pathname]);

  const links = user
    ? [
        ["/dashboard", "Dashboard"],
        ["/applications", "My Applications"],
        ["/apply", "Apply for a Loan"],
        ["/help", "Help"],
      ]
    : [
        ["/", "Home"],
        ["/apply", "Apply for a Loan"],
        ["/applications", "My Applications"],
        ["/help", "Help"],
      ];

  return (
    <header className="topnav">
      <div className="topnav-inner">
        <Link to={user ? "/dashboard" : "/"} className="brand" aria-label="CrediFlow home">
          <Logo />
        </Link>
        <nav className={`nav-links${open ? " open" : ""}`} aria-label="Main">
          {links.map(([to, label]) => (
            <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) => (isActive ? "active" : "")}>
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="nav-actions">
          {user ? (
            <>
              <NotificationBell />
              <UserMenu />
            </>
          ) : (
            <Button to="/signin">Sign In</Button>
          )}
          <button
            type="button"
            className="icon-btn nav-toggle"
            aria-label={open ? "Close menu" : "Open menu"}
            aria-expanded={open}
            onClick={() => setOpen((value) => !value)}
          >
            {open ? <X size={24} /> : <Menu size={24} />}
          </button>
        </div>
      </div>
    </header>
  );
}

export function Layout() {
  const config = useConfig();
  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <div className="demo-banner" role="note">
        <TriangleAlert size={16} aria-hidden="true" />
        <span>
          <strong>Demo.</strong> Simulated lending: no real credit check, identity verification or
          money. Please use fictional details.
        </span>
      </div>
      <TopNav />
      <main id="main">
        <Outlet />
      </main>
      <footer className="footer">
        <div className="footer-inner">
          <Logo size={26} />
          <p>{config.disclaimer}</p>
          <p>
            <Link to="/help">Help</Link> · <a href={`mailto:${config.support_email}`}>Contact support</a>
          </p>
        </div>
      </footer>
    </div>
  );
}
