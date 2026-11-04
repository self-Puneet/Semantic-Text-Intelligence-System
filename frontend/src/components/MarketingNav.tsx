import { Link, useLocation } from "react-router-dom";

const LINKS = [
  { to: "/", label: "Product" },
  { to: "/integration", label: "Integration" },
  { to: "/demo", label: "Demo" },
  { to: "/dashboard", label: "Dashboard" },
];

export default function MarketingNav() {
  const location = useLocation();
  return (
    <div className="flex items-center justify-between border-b border-stone-200 px-8 py-5 sm:px-16">
      <Link to="/" className="flex items-center gap-2.5">
        <div className="flex h-7 w-7 items-center justify-center rounded-md bg-brand-600 text-sm font-bold text-white">
          S
        </div>
        <span className="text-[15px] font-semibold text-stone-900">Semantic Text Intelligence</span>
      </Link>
      <div className="hidden items-center gap-8 text-sm text-stone-500 md:flex">
        {LINKS.map((l) => (
          <Link
            key={l.to}
            to={l.to}
            className={location.pathname === l.to ? "font-medium text-stone-900" : "hover:text-stone-900"}
          >
            {l.label}
          </Link>
        ))}
      </div>
      <Link
        to="/integration"
        className="rounded-lg bg-brand-600 px-4 py-2 text-[13px] font-semibold text-white hover:bg-brand-700"
      >
        Get started
      </Link>
    </div>
  );
}
