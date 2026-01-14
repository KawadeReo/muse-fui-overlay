import asyncio
import sys
import bleak
from importlib.metadata import version

print(f"Python version: {sys.version}")
print(f"Bleak version: {version('bleak')}")

# Muse UUIDs
CONTROL_UUID = "273e0001-4c4d-454d-96be-f03bac821358"
EEG_UUID = "273e0013-4c4d-454d-96be-f03bac821358"
OTHER_UUID = "273e0014-4c4d-454d-96be-f03bac821358"

async def debug_connection():
    address = "00:55:DA:BB:C7:D2"

    # まずスキャンしてデバイスを発見（最大3回試行）
    target = None
    for attempt in range(3):
        print(f"\n[1] Scanning for devices (attempt {attempt + 1}/3)...")
        devices = await bleak.BleakScanner.discover(timeout=10.0)

        for d in devices:
            print(f"  Found: {d.name} - {d.address}")
            if d.address.upper() == address.upper():
                target = d
                break

        if target:
            break
        print("  Target not found, retrying...")
        await asyncio.sleep(1)

    if not target:
        print(f"Device {address} not found after 3 attempts!")
        return

    print(f"\n[2] Connecting...")

    try:
        client = bleak.BleakClient(target, timeout=30.0)
        await client.connect()

        print(f"Connected: {client.is_connected}")
        print(f"Device: {client.name}")

        # サービスと特性を詳細に列挙
        print("\n[3] Services and Characteristics:")
        for service in client.services:
            print(f"\n  Service: {service.uuid}")
            for char in service.characteristics:
                props = ", ".join(char.properties)
                print(f"    Char: {char.uuid} [{props}]")

        # Muse特性を確認
        print("\n[4] Checking Muse characteristics...")
        try:
            control_char = client.services.get_characteristic(CONTROL_UUID)
            print(f"  CONTROL: Found - {control_char.uuid}")
        except Exception as e:
            print(f"  CONTROL: NOT FOUND - {e}")

        try:
            eeg_char = client.services.get_characteristic(EEG_UUID)
            print(f"  EEG: Found - {eeg_char.uuid}")
        except Exception as e:
            print(f"  EEG: NOT FOUND - {e}")

        try:
            other_char = client.services.get_characteristic(OTHER_UUID)
            print(f"  OTHER: Found - {other_char.uuid}")
        except Exception as e:
            print(f"  OTHER: NOT FOUND - {e}")

        # 簡単な初期化を試みる
        print("\n[5] Trying to send command...")
        try:
            # コマンドをエンコード（OpenMuseと同じ方式）
            cmd = "v6"
            encoded = bytes([len(cmd) + 1]) + cmd.encode("utf-8") + b"\n"
            print(f"  Sending: {encoded}")
            await client.write_gatt_char(CONTROL_UUID, encoded, response=False)
            print("  Command sent successfully!")
            await asyncio.sleep(0.5)
        except Exception as e:
            print(f"  Failed to send command: {type(e).__name__}: {e}")

        # 接続状態を監視
        print("\n[6] Monitoring connection...")
        for i in range(6):
            await asyncio.sleep(0.5)
            print(f"  [{i*0.5:.1f}s] Connected: {client.is_connected}")
            if not client.is_connected:
                print("  Connection lost!")
                break

        await client.disconnect()
        print("\nDisconnected cleanly.")

    except asyncio.TimeoutError:
        print("Connection timed out!")
    except Exception as e:
        import traceback
        print(f"Error: {type(e).__name__}: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(debug_connection())
