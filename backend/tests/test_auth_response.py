import unittest
import uuid
from types import SimpleNamespace

from backend.api.routes.auth import UserResponse


class UserResponseTests(unittest.TestCase):
    def test_response_serializes_uuid_user_id(self):
        user_id = uuid.uuid4()
        user = SimpleNamespace(
            id=user_id,
            username="test-user",
            email="test-user@example.com",
        )

        response = UserResponse.model_validate(user)

        self.assertEqual(response.id, user_id)


if __name__ == "__main__":
    unittest.main()
