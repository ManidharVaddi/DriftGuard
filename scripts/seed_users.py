"""Seed initial allowed users for DriftGuard authentication."""

from driftguard.infrastructure.auth_store import AuthStore

def main():
    store = AuthStore()

    # Add the Head (you can change these emails)
    users = [
        ("manidharbtech4@gmail.com", "Project Head", "head"),
        ("junior1@company.com", "Junior Developer 1", "junior"),
        ("junior2@company.com", "Junior Developer 2", "junior"),
    ]

    for email, name, role in users:
        success = store.add_user(email, name, role)
        if success:
            print(f"Added: {email} ({role})")
        else:
            print(f"Already exists or failed: {email}")

    print("\nCurrent allowed users:")
    for user in store.list_users():
        print(f"  - {user['email']} | {user['name']} | {user['role']}")

if __name__ == "__main__":
    main()