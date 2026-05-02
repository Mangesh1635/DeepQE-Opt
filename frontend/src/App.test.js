import { render, screen } from '@testing-library/react';
import App from './App';

test('renders translation form', () => {
  render(<App />);
  expect(screen.getByRole('heading', { name: /deepqe/i })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: /translate/i })).toBeInTheDocument();
});
