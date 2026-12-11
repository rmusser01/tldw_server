import { expect, test } from './helpers/fixtures';

for (const width of [1280, 390]) {
  test(`cancelling and confirming a row action restores keyboard focus at ${width}px`, async ({ page, projectEnv, seededSession }) => {
    const key = projectEnv.authMode === 'single_user';
    await seededSession.as('admin', key ? 'single_user_admin' : 'jwt_admin');
    await page.setViewportSize({ width, height: 850 });
    const create = () => page.request.post('/api/proxy/admin/registration-codes', {
      data: { max_uses: 2, expiry_days: 1, role_to_grant: 'user' },
    });
    const spare = await create();
    const target = await create();
    expect(spare.ok()).toBe(true);
    expect(target.ok()).toBe(true);
    const { code, id } = await target.json();
    const mutations: string[] = [];
    page.on('request', req => { if (req.method() === 'DELETE') mutations.push(new URL(req.url()).pathname); });
    await page.goto('/users/registration');
    const list = page.getByRole('region', { name: 'Registration code list' });
    const row = list.getByRole('listitem').filter({ has: page.getByText(code, { exact: true }) });
    const trigger = row.getByRole('button', { name: 'Delete registration code' });
    for (const cancel of ['Escape', 'Cancel']) {
      await trigger.focus();
      await page.keyboard.press('Enter');
      const dialog = page.getByRole('dialog', { name: 'Delete registration code' });
      await expect(dialog).toBeVisible();
      await page.keyboard.press('Tab');
      expect(await dialog.evaluate(element => element.contains(document.activeElement))).toBe(true);
      if (cancel === 'Escape') await page.keyboard.press('Escape');
      else await dialog.getByRole('button', { name: 'Cancel' }).click();
      await expect(trigger).toBeFocused();
      expect(mutations).toHaveLength(0);
    }
    await page.keyboard.press('Enter');
    await page.getByRole('dialog').getByRole('button', { name: 'Delete', exact: true }).click();
    await expect(row).toHaveCount(0);
    expect(mutations).toEqual([`/api/proxy/admin/registration-codes/${id}`]);
    await expect(list.locator('button:focus')).toHaveAccessibleName(/registration code/i);
  });
}
