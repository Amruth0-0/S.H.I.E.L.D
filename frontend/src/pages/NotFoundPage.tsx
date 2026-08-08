import React from 'react';
import { Link } from 'react-router-dom';
import { Shield, ArrowLeft } from 'lucide-react';

const NotFoundPage: React.FC = () => {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-6 text-center">
      <div className="flex h-16 w-16 items-center justify-center rounded-xl border border-white/8 bg-white/4">
        <Shield className="h-8 w-8 text-white/15" />
      </div>
      <div>
        <p className="text-7xl font-black text-white/10">404</p>
        <p className="mt-2 text-base font-semibold text-white/60">Page not found</p>
        <p className="mt-1 text-sm text-white/30">
          The page you are looking for does not exist.
        </p>
      </div>
      <Link
        to="/"
        className="flex items-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-indigo-500"
      >
        <ArrowLeft className="h-4 w-4" />
        Back to Home
      </Link>
    </div>
  );
};

export default NotFoundPage;
